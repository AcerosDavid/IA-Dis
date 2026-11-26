"""Contexto compartido entre paginas de la UI Qt."""
from __future__ import annotations

from src.batch.jobs import GestorJobs
from src.config import Settings, load_config


class AppContext:
    """Contenedor thread-safe de servicios compartidos (gestor de jobs, config)."""

    def __init__(self) -> None:
        self.config: Settings = load_config()
        self._gestor: GestorJobs | None = None

    @property
    def gestor(self) -> GestorJobs:
        """GestorJobs perezoso: se crea al primer uso (ya migra la DB)."""
        if self._gestor is None:
            self._gestor = GestorJobs(self.config)
        return self._gestor

    def shutdown(self) -> None:
        if self._gestor is not None:
            try:
                self._gestor.shutdown()
            except Exception:
                pass
            self._gestor = None
