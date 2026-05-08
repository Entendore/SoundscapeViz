"""
Audio playback engine using Qt Multimedia.
Handles conversion of numpy arrays to playable audio with full controls.
"""

import numpy as np
import time
from PySide6.QtCore import QBuffer, QIODevice, QByteArray, QTimer, Signal, QObject
from config import SAMPLE_RATE

try:
    from PySide6.QtMultimedia import QAudioSink, QAudioFormat, QMediaDevices
    HAS_AUDIO = True
except ImportError:
    HAS_AUDIO = False

try:
    from logging_config import get_logger
    logger = get_logger("AudioEngine")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class AudioEngine(QObject):
    """Audio playback engine with volume, looping, seeking, and level meter."""
    
    playback_started = Signal(float)
    playback_progress = Signal(float)
    playback_finished = Signal()
    playback_state_changed = Signal(bool)
    audio_level = Signal(float, float)
    volume_changed = Signal(float)
    
    def __init__(self, sr: int = SAMPLE_RATE, parent=None):
        super().__init__(parent)
        self.sr = sr
        self.sink = None
        self.available = False
        self._current_buffer = None
        self._is_playing = False
        self._is_paused = False
        self._duration = 0.0
        self._start_time = 0
        self._pause_elapsed = 0
        self._volume = 0.8
        self._loop = False
        self._audio_data = None
        self._audio_int16 = None
        
        self._progress_timer = QTimer()
        self._progress_timer.setInterval(30)
        self._progress_timer.timeout.connect(self._update_progress)
        
        self._level_timer = QTimer()
        self._level_timer.setInterval(50)
        self._level_timer.timeout.connect(self._update_level)
        
        self._initialize()
        logger.info(f"AudioEngine initialized (SR={sr}, Available={HAS_AUDIO})")
    
    def _initialize(self) -> None:
        if not HAS_AUDIO:
            logger.warning("Qt Multimedia not available - audio disabled")
            return
        
        try:
            fmt = QAudioFormat()
            fmt.setSampleRate(self.sr)
            fmt.setChannelCount(1)
            
            try:
                fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            except AttributeError:
                fmt.setSampleSize(16)
                fmt.setSampleType(QAudioFormat.SampleType.SignedInt)
                fmt.setByteOrder(QAudioFormat.ByteOrder.LittleEndian)
                fmt.setCodec("audio/pcm")
            
            device = QMediaDevices.defaultAudioOutput()
            if device is None:
                logger.warning("No audio output device found")
                return
            
            self.sink = QAudioSink(device, fmt)
            self.sink.setVolume(self._volume)
            
            self.available = True
            logger.info(f"Audio output: {device.description()}")
        except Exception as e:
            logger.error(f"Audio initialization failed: {e}")
            self.available = False

    def _update_progress(self) -> None:
        if not self._is_playing or self._duration <= 0:
            return
        elapsed = self._pause_elapsed + (time.time() - self._start_time)
        progress = min(1.0, elapsed / self._duration)
        self.playback_progress.emit(progress)
        
        # Detect when playback is finished via timer instead of stateChanged signal
        if progress >= 1.0:
            self._progress_timer.stop()
            self._level_timer.stop()
            self._is_playing = False
            self._is_paused = False
            self.playback_state_changed.emit(False)
            
            if self._loop and self._audio_data is not None:
                self._do_play(self._audio_data)
            else:
                self.playback_finished.emit()
    
    def _update_level(self) -> None:
        if not self._is_playing or self._audio_int16 is None:
            self.audio_level.emit(0.0, 0.0)
            return
        
        elapsed = self._pause_elapsed + (time.time() - self._start_time)
        sample_pos = int(elapsed * self.sr)
        window_size = min(512, len(self._audio_int16))
        start = max(0, sample_pos - window_size // 2)
        end = min(len(self._audio_int16), start + window_size)
        
        if end > start:
            window = self._audio_int16[start:end].astype(np.float32) / 32767.0
            rms = np.sqrt(np.mean(window ** 2))
            peak = np.max(np.abs(window))
            self.audio_level.emit(rms, peak)
        else:
            self.audio_level.emit(0.0, 0.0)
    
    @property
    def is_playing(self) -> bool:
        return self._is_playing
    
    @property
    def volume(self) -> float:
        return self._volume
    
    @property
    def loop(self) -> bool:
        return self._loop
    
    @volume.setter
    def volume(self, value: float):
        self._volume = max(0.0, min(1.0, value))
        if self.sink is not None:
            self.sink.setVolume(self._volume)
        self.volume_changed.emit(self._volume)
    
    @loop.setter
    def loop(self, value: bool):
        self._loop = value
    
    def seek(self, position: float) -> None:
        if self._audio_data is None:
            return
        position = max(0.0, min(1.0, position))
        if self._is_playing:
            self._pause_elapsed = position * self._duration
            self._start_time = time.time()
            self.playback_progress.emit(position)
    
    def pause(self) -> None:
        if not self._is_playing or self._is_paused:
            return
        self._pause_elapsed += time.time() - self._start_time
        self._is_paused = True
        if self.sink is not None and hasattr(self.sink, 'suspend'):
            self.sink.suspend()
        self._progress_timer.stop()
        self._level_timer.stop()
    
    def resume(self) -> None:
        if not self._is_paused:
            return
        self._start_time = time.time()
        self._is_paused = False
        if self.sink is not None and hasattr(self.sink, 'resume'):
            self.sink.resume()
        self._progress_timer.start()
        self._level_timer.start()
    
    def toggle_pause(self) -> None:
        self.resume() if self._is_paused else self.pause()
    
    def _prepare_audio(self, audio_np: np.ndarray) -> np.ndarray:
        max_val = np.max(np.abs(audio_np))
        normalized = audio_np / max_val * 0.8 if max_val > 0 else audio_np
        return (normalized * 32767 * self._volume).astype(np.int16)
    
    def _do_play(self, audio_np: np.ndarray) -> bool:
        if not self.available or self.sink is None or audio_np is None or len(audio_np) == 0:
            return False
        
        try:
            self._audio_data = audio_np
            self._audio_int16 = self._prepare_audio(audio_np)
            self._duration = len(audio_np) / self.sr
            
            byte_array = QByteArray(self._audio_int16.tobytes())
            
            # Reuse a single QBuffer to avoid thread race conditions with Qt's background audio thread
            if self._current_buffer is None:
                self._current_buffer = QBuffer(self)
            else:
                # Safe to close now because stop() uses reset() to detach the background thread
                self._current_buffer.close()
                
            self._current_buffer.setData(byte_array)
            
            if not self._current_buffer.open(QIODevice.OpenModeFlag.ReadOnly):
                return False
            
            self._start_time = time.time()
            self._pause_elapsed = 0
            self.sink.start(self._current_buffer)
            self._progress_timer.start()
            self._level_timer.start()
            
            self._is_playing = True
            self._is_paused = False
            self.playback_started.emit(self._duration)
            self.playback_state_changed.emit(True)
            return True
        except Exception as e:
            logger.error(f"Playback failed: {e}")
            self._is_playing = False
            return False
    
    def play(self, audio_np: np.ndarray) -> bool:
        logger.info(f"Playing audio: {len(audio_np)} samples ({len(audio_np)/self.sr*1000:.1f}ms)")
        self.stop()
        return self._do_play(audio_np)
    
    def stop(self) -> None:
        self._progress_timer.stop()
        self._level_timer.stop()
        self.audio_level.emit(0.0, 0.0)
        
        if self.sink is not None:
            try:
                # reset() safely drops buffered data and disconnects the IODevice 
                # on the background thread, preventing 'device not open' read errors
                if hasattr(self.sink, 'reset'):
                    self.sink.reset()
                else:
                    self.sink.stop()
            except Exception:
                pass
        
        self._is_playing = False
        self._is_paused = False
        self._pause_elapsed = 0
        self.playback_state_changed.emit(False)
    
    def get_audio_as_wav_bytes(self, audio_np: np.ndarray) -> bytes:
        """Convert audio to WAV format bytes for export."""
        import struct
        import io
        
        audio_int16 = self._prepare_audio(audio_np)
        n_samples = len(audio_int16)
        n_channels = 1
        bits_per_sample = 16
        byte_rate = self.sr * n_channels * bits_per_sample // 8
        block_align = n_channels * bits_per_sample // 8
        data_size = n_samples * block_align
        
        buffer = io.BytesIO()
        buffer.write(b'RIFF')
        buffer.write(struct.pack('<I', 36 + data_size))
        buffer.write(b'WAVE')
        buffer.write(b'fmt ')
        buffer.write(struct.pack('<I', 16))
        buffer.write(struct.pack('<H', 1))
        buffer.write(struct.pack('<H', n_channels))
        buffer.write(struct.pack('<I', self.sr))
        buffer.write(struct.pack('<I', byte_rate))
        buffer.write(struct.pack('<H', block_align))
        buffer.write(struct.pack('<H', bits_per_sample))
        buffer.write(b'data')
        buffer.write(struct.pack('<I', data_size))
        buffer.write(audio_int16.tobytes())
        
        return buffer.getvalue()
    
    def cleanup(self) -> None:
        self.stop()
        if self._current_buffer is not None:
            self._current_buffer.close()
            self._current_buffer.deleteLater()
            self._current_buffer = None
        self._progress_timer.deleteLater()
        self._level_timer.deleteLater()