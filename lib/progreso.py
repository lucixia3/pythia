r"""Barra de progreso para la linea de comandos. Fase 5f.

    from progreso import Barra

    b = Barra([("cta", "pintando la CTA", 0.5, None),
               ("ncct", "pintando el NCCT", 0.5, None)])
    b.etapa("cta", total=25)
    b.paso(3, 25)
    b.cierra()

    [######################--------]  71%  pintando el NCCT  18/25   19m04s  faltan ~7m

Un caso tarda media hora y los pintores solo avisan cada 10 pasos de difusion
(`progress` en `model.py`, que es read-only y no se toca). Entre dos avisos la
barra NO se queda parada: interpola con lo que costo lo ya hecho y un hilo la
redibuja cada medio segundo. Si el tramo siguiente tarda mas de lo previsto se
frena en el borde del paso -- nunca lo adelanta, asi que el porcentaje no baja.

Las etapas que no cuentan pasos (ensamblar, cargar los pintores, exportar) llevan
una duracion estimada y avanzan con el reloj hasta el 97 %; el 3 % que falta lo
cierra la etapa siguiente.

Todo lo que se quiera escribir mientras la barra esta viva tiene que pasar por
`log()`, que limpia la linea antes; un `print` suelto la parte por la mitad. Para
un tramo que imprime por su cuenta -- cargar un checkpoint, por ejemplo -- esta
`pausada()`.

Si la salida no es una terminal (redirigida a un fichero, o dentro de otro
proceso) no hay `\r` que valga: entonces escribe una linea suelta cada vez que el
porcentaje sube 5 puntos, que en un log se lee igual de bien.
"""
from __future__ import annotations

import contextlib
import shutil
import sys
import threading
import time


def _hms(s):
    s = max(0, int(s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def _glifos(stream):
    """Bloques Unicode si la consola los admite; si no, ASCII.

    La consola de Windows con codepage 1252 no sabe escribir U+2588 y lanza
    UnicodeEncodeError en mitad del pintado, que seria una forma absurda de
    perder media hora de GPU.
    """
    try:
        "█░".encode(getattr(stream, "encoding", None) or "ascii")
        return "█", "░"
    except (UnicodeEncodeError, LookupError):
        return "#", "-"


class Barra:
    """`etapas`: lista de (clave, titulo, peso, segundos estimados o None).

    Los pesos se normalizan solos, asi que pueden darse como fracciones o como
    minutos; lo unico que importa es la proporcion entre ellos.
    """

    def __init__(self, etapas, ancho=30, stream=None, activa=True):
        self.stream = stream or sys.stdout
        self.activa = bool(activa)
        self.ancho = int(ancho)
        self.lleno, self.vacio = _glifos(self.stream)
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        suma = sum(max(float(e[2]), 0.0) for e in etapas) or 1.0
        self.orden = [e[0] for e in etapas]
        self.titulo, self.peso, self.estimado, self.base = {}, {}, {}, {}
        acum = 0.0
        for clave, titulo, peso, est in etapas:
            self.titulo[clave] = titulo
            self.peso[clave] = max(float(peso), 0.0) / suma
            self.estimado[clave] = est
            self.base[clave] = acum
            acum += self.peso[clave]
        self._lock = threading.RLock()
        self._fin = threading.Event()
        self._hilo = None
        self._largo = 0            # ancho de lo ultimo escrito, para borrarlo
        self._pct_escrito = -99    # solo para el modo sin terminal
        self.t0 = time.time()
        self.clave = None
        self.total = None
        self.hecho = 0
        self.t_etapa = self.t0
        self.t_ult = None

    # -- uso ---------------------------------------------------------------
    def etapa(self, clave, total=None):
        with self._lock:
            self.clave = clave
            self.total = int(total) if total else None
            self.hecho = 0
            self.t_etapa = time.time()
            self.t_ult = None
        self._arranca()
        self._dibuja(fuerza=True)

    def paso(self, hecho, total=None):
        with self._lock:
            if total:
                self.total = int(total)
            self.hecho = int(hecho)
            self.t_ult = time.time()
        self._dibuja()

    def callback(self):
        """El `progress(i, n)` que esperan `model.sample` y `model_ncct.sample`."""
        return lambda i, n: self.paso(i, n)

    def log(self, texto):
        with self._lock:
            self._borra()
            self.stream.write(f"{texto}\n")
            self.stream.flush()
            self._dibuja(fuerza=True)

    @contextlib.contextmanager
    def pausada(self):
        """Para el hilo y deja la linea limpia: para tramos que imprimen solos."""
        self._para()
        with self._lock:
            self._borra()
        try:
            yield
        finally:
            if self.clave is not None:
                self._arranca()
                self._dibuja(fuerza=True)

    def cierra(self, texto=None):
        self._para()
        with self._lock:
            self._borra()
            self.clave = None
            if texto:
                self.stream.write(f"{texto}\n")
                self.stream.flush()

    # -- dentro ------------------------------------------------------------
    def _arranca(self):
        if not self.activa or self._hilo is not None:
            return
        self._fin.clear()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()

    def _para(self):
        h, self._hilo = self._hilo, None
        if h is not None:
            self._fin.set()
            h.join(timeout=1.0)
        self._fin.clear()

    def _bucle(self):
        while not self._fin.wait(0.5):
            self._dibuja()

    def _frac_etapa(self, ahora):
        if self.clave is None:
            return 0.0
        if self.total:
            f = self.hecho / self.total
            if self.t_ult and 0 < self.hecho < self.total:
                # lo que costo cada paso de los ya hechos -> por donde vamos ahora
                por_paso = (self.t_ult - self.t_etapa) / self.hecho
                if por_paso > 0:
                    # el 97 % es el techo de lo interpolado: el 100 % de una etapa
                    # lo da el aviso de verdad, no la estimacion
                    f = min((self.hecho + (ahora - self.t_ult) / por_paso)
                            / self.total, 0.97)
            return min(f, 1.0)
        est = self.estimado.get(self.clave)
        if est:
            return min((ahora - self.t_etapa) / float(est), 0.97)
        return 0.0

    def _frac(self, ahora):
        if self.clave is None:
            return 1.0
        return min(self.base[self.clave]
                   + self.peso[self.clave] * self._frac_etapa(ahora), 0.999)

    def _linea(self, ahora):
        f = self._frac(ahora)
        n = int(round(f * self.ancho))
        txt = (f"[{self.lleno * n}{self.vacio * (self.ancho - n)}] {f * 100:3.0f}%"
               f"  {self.titulo.get(self.clave, '')}")
        if self.total:
            txt += f"  {min(self.hecho, self.total)}/{self.total}"
        t = ahora - self.t0
        txt += f"   {_hms(t)}"
        if f > 0.02:
            txt += f"  faltan ~{_hms(t * (1 - f) / f)}"
        return txt[:max(20, shutil.get_terminal_size((100, 20)).columns - 1)]

    def _borra(self):
        if self.tty and self._largo:
            self.stream.write("\r" + " " * self._largo + "\r")
            self.stream.flush()
        self._largo = 0

    def _dibuja(self, fuerza=False):
        if not self.activa or self.clave is None:
            return
        with self._lock:
            ahora = time.time()
            if self.tty:
                linea = self._linea(ahora)
                relleno = " " * max(0, self._largo - len(linea))
                self.stream.write("\r" + linea + relleno)
                self.stream.flush()
                self._largo = len(linea)
            else:
                pct = int(self._frac(ahora) * 100)
                if fuerza or pct >= self._pct_escrito + 5:
                    self._pct_escrito = pct
                    self.stream.write(self._linea(ahora) + "\n")
                    self.stream.flush()
