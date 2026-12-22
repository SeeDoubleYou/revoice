"""ReVoice: dub a video into another language with the original actors' cloned voices.

    from revoice import dub
    result = dub("Home Alone.mkv", "nl").run()
    print(result.output)            # Home Alone.nl.mkv
"""

from .events import Event
from .options import Options
from .pipeline import Job, Result, dub
from .script import Script, Speaker, Utterance

__version__ = "0.1.0"
__all__ = ["dub", "Job", "Result", "Options", "Event", "Script", "Speaker", "Utterance"]
