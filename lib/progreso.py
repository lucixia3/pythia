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
    try:
        "█░".encode(getattr(stream, "encoding", None) or "ascii")
        return "█", "░"
    except (UnicodeEncodeError, LookupError):
        return "#", "-"


class Barra:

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
        self._largo = 0
        self._pct_escrito = -99
        self.t0 = time.time()
        self.clave = None
        self.total = None
        self.hecho = 0
        self.t_etapa = self.t0
        self.t_ult = None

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
        return lambda i, n: self.paso(i, n)

    def log(self, texto):
        with self._lock:
            self._borra()
            self.stream.write(f"{texto}\n")
            self.stream.flush()
            self._dibuja(fuerza=True)

    @contextlib.contextmanager
    def pausada(self):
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
                por_paso = (self.t_ult - self.t_etapa) / self.hecho
                if por_paso > 0:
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
