"""Обёртка над lameenc для стриминговой записи MP3 (CBR).

PCM-данные подаются порциями в формате s16le, MP3-файл растёт
постепенно, поэтому запись можно вести неограниченно долго.
"""

from __future__ import annotations

import lameenc


class Mp3Writer:
    """Пишет PCM-данные (s16le) в MP3-файл по мере поступления."""

    def __init__(self, path: str, sample_rate: int, channels: int,
                 bitrate: int = 192) -> None:
        if channels not in (1, 2):
            raise ValueError(f"LAME поддерживает только 1-2 канала, получено {channels}")
        self.path = path
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.bitrate = int(bitrate)
        self._file = open(path, "wb")

        enc = lameenc.Encoder()
        enc.set_bit_rate(self.bitrate)
        enc.set_in_sample_rate(self.sample_rate)
        enc.set_channels(self.channels)
        enc.set_quality(2)  # высокое качество кодирования
        self._enc = enc

    def write(self, pcm_s16le: bytes) -> None:
        """Кодирует очередной кусок PCM и дописывает MP3 в файл."""
        if not pcm_s16le:
            return
        data = self._enc.encode(pcm_s16le)
        if data:
            self._file.write(data)

    def close(self) -> None:
        """Сбрасывает буфер кодировщика и закрывает файл (идемпотентно)."""
        try:
            data = self._enc.flush()
            if data:
                self._file.write(data)
        finally:
            if not self._file.closed:
                self._file.close()

    def __enter__(self) -> "Mp3Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
