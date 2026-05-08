"""
Audio playback engine using Qt Multimedia.
Handles conversion of numpy arrays to playable audio.
"""

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QByteArray
from config import SAMPLE_RATE

try:
    from PySide6.QtMultimedia import QAudioSink, QAudioFormat, QMediaDevices
    HAS_AUDIO = True
except ImportError:
    HAS_AUDIO = False


class AudioEngine:
    """
    Audio playback engine for synthetic bird calls.
    Converts numpy arrays to PCM audio and plays through system audio.
    """
    
    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        self.sink = None
        self.available = False
        self._current_buffer = None
        self._initialize()
    
    def _initialize(self) -> None:
        """Set up audio output device."""
        if not HAS_AUDIO:
            return
        
        try:
            fmt = QAudioFormat()
            fmt.setSampleRate(self.sr)
            fmt.setChannelCount(1)
            
            # Handle different Qt6 versions
            try:
                fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            except AttributeError:
                # Fallback for older Qt6 versions
                fmt.setSampleSize(16)
                fmt.setSampleType(QAudioFormat.SampleType.SignedInt)
                fmt.setByteOrder(QAudioFormat.ByteOrder.LittleEndian)
                fmt.setCodec("audio/pcm")
            
            # Get default audio output device
            device = QMediaDevices.defaultAudioOutput()
            if device is None:
                return
            
            self.sink = QAudioSink(device, fmt)
            self.available = True
            
        except Exception as e:
            self.available = False
    
    def play(self, audio_np: np.ndarray) -> bool:
        """
        Play audio from numpy array.
        
        Args:
            audio_np: Audio samples (float64, normalized -1 to 1)
            
        Returns:
            True if playback started successfully
        """
        if not self.available or self.sink is None:
            return False
        
        if audio_np is None or len(audio_np) == 0:
            return False
        
        try:
            # Stop any current playback
            self.stop()
            
            # Clean up previous buffer
            if self._current_buffer is not None:
                self._current_buffer.close()
                self._current_buffer.deleteLater()
                self._current_buffer = None
            
            # Normalize and convert to int16
            max_val = np.max(np.abs(audio_np))
            if max_val > 0:
                normalized = audio_np / max_val * 0.8
            else:
                normalized = audio_np
            
            samples_int16 = (normalized * 32767).astype(np.int16)
            
            # Create buffer
            byte_array = QByteArray(samples_int16.tobytes())
            self._current_buffer = QBuffer()
            self._current_buffer.setData(byte_array)
            
            if not self._current_buffer.open(QIODevice.OpenModeFlag.ReadOnly):
                return False
            
            self.sink.start(self._current_buffer)
            return True
            
        except Exception:
            return False
    
    def stop(self) -> None:
        """Stop current playback."""
        if self.sink is not None:
            try:
                self.sink.stop()
            except Exception:
                pass
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.stop()
        if self._current_buffer is not None:
            self._current_buffer.close()
            self._current_buffer.deleteLater()
            self._current_buffer = None