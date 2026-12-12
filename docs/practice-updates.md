# Practice page changes

## Choosing a reading

| Before | After |
| --- | --- |
| Starting recognition required clearing the active drill by hand. | **Clear prompt to recognize speech** clears text, reading, target and particle together when recognition is configured. |
| Correcting a transcript required retyping the whole guess. | **Edit the recognized reading** opens the override and fills in the guessed kana. **Analyze again** reuses the recording. |
| A weak guess could look like a confirmed reading. | The Kokoro model can flag an uncertain guess. The page retains the raw contour and offers correction while withholding the grade. |
| Inputs could change while a request was in progress. | Prompt edits, drill changes and individual replay are locked during microphone capture and analysis. |

## Listening and feedback

| Before | After |
| --- | --- |
| A media playback progress event stopped each clip. | Web Audio schedules playback for the estimated duration of each mora. A new selection interrupts the previous one. |
| A second phrase could influence the pitch cue for a word. | A detected gap of at least 180 ms suppresses comparisons across the take and keeps the measured timeline available. |
| The audio picker listed several common file extensions. | It also explicitly accepts FLAC for testing with Kokoro recordings. |

## Readability and controls

| Before | After |
| --- | --- |
| Small replay and text controls had content-sized hit areas. | Replay buttons have a 40 px minimum size and text controls have a 40 px minimum height. These increase to 44 px on coarse pointers. |
| Dynamic values used proportional numerals. | Tabular numbers keep pitch and time labels stable. Headings balance and paragraph text wraps to reduce isolated words. |
| Buttons lacked press feedback. | A short scale transition responds to presses when the OS permits motion. |

The browser and physical microphone still need a desktop check. The sandbox blocks browser startup and TCP listeners. The HTTP handler can be exercised on in-memory streams, which covers requests, analysis and response data.
