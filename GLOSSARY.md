# Voice Insights

Analyzes the transcripts produced by the transcription pipeline (WhisperX) with pysentimiento models.

## Language

**Job**:
One unit of queued work: a single audio's trip through transcription and analysis, tracked from upload to result.
_Avoid_: Task, request

**Transcript**:
The text WhisperX produces for one audio, split into Segments, with a detected language.
_Avoid_: Transcription (for the result), text

**Segment**:
A stretch of a Transcript with a start, an end, a speaker and its text; the smallest thing an Analysis labels.
_Avoid_: Sentence, chunk, utterance

**Speaker**:
A voice that diarization tells apart inside one Transcript, labelled per Job (`SPEAKER_00`); not a known person.
_Avoid_: Person, participant, user

**Voice**:
The same voice recognised across Jobs of one Tenant, without a name; each Speaker points to at most one Voice.
_Avoid_: Speaker (that one lives inside a single Transcript), person, profile

**Identity**:
Who a Voice is, as its Tenant says it: a name or the Tenant's own customer ID. The system never infers it.
_Avoid_: Name (it may be an ID), profile

**Tenant**:
An organisation that uses the service and owns its Jobs, Voices and privacy policy.
_Avoid_: Client, customer (those are the Tenant's own customers, who speak in the audio), account

**Analysis**:
One kind of NLP labelling run over Segments: sentiment, emotion, hate speech, irony, NER, POS or targeted sentiment.
_Avoid_: Task (pysentimiento's `task=` argument keeps that name), model
