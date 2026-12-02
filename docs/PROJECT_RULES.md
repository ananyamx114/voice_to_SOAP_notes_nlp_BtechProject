# Rules Used Across the Voice-to-SOAP Project

This document distinguishes three kinds of rules: **fixed Python rules**, **configurable processing thresholds**, and **instructions given to the models**. They serve different purposes. A Python check can guarantee that an ID exists; an instruction asking Qwen to preserve negation cannot guarantee that it will interpret negation correctly.

There are two separate implementations in the repository: the **completed four-section SOAP generation plus post-generation audit**, and an **older evidence-cited pipeline**. Some optional rules belong only to the latter.

## 1. Input and audio-processing rules

Before processing an encounter, we check that:

- Its encounter ID is present and unique within the manifest.
- A real audio file or transcript is supplied.
- Language and dataset split are specified.
- Referenced audio files exist.

For audio, we:

- Decode it into a finite, non-empty waveform.
- Convert multiple channels to mono.
- Resample to **16 kHz**.
- Check the resulting duration and record clipping/amplitude information.
- Preserve the original recording.

We do not currently apply a clinically validated denoising or acoustic-quality correction system.

Silero VAD is a **learned speech detector**. The fixed settings around its predictions are:

| Setting | Current demo value |
|---|---:|
| Speech probability threshold | 0.5 |
| Minimum speech duration | 250 ms |
| Minimum silence duration | 100 ms |
| Speech padding | 100 ms |

These control which intervals are treated as speech. They do not establish that every spoken word was retained correctly.

Whisper has additional decoding settings, including repetition/compression, log-probability and no-speech thresholds. These are **decoding heuristics**, not medical interpretation rules.

## 2. Speaker assignment and utterance-construction rules

The acoustic model produces speaker intervals. Python assigns each timestamped ASR word to the speaker interval with the **greatest temporal overlap**. If no assignment is available, the speaker remains unknown.

For the audio demonstration, a new utterance starts when:

- The acoustic speaker changes.
- A sentence-ending punctuation mark is reached.
- The gap between words exceeds **one second**.
- The grouped utterance would exceed **30 seconds**.

Common abbreviations such as `Mr.`, `Mrs.`, `Dr.`, `e.g.` and `i.e.` are excluded from the sentence-ending rule.

We assign:

- **W IDs** to ASR words.
- **U IDs** to grouped source utterances.
- **C IDs** to audited note spans.

Every grouped utterance retains its contributing word IDs and audio start/end times. Missing timestamps are not invented, and words must not disappear during grouping.

Doctor/patient roles are **model interpretations**, with deterministic validation around them:

- Only `doctor`, `patient` or `unknown` is accepted.
- The audio-demo classifier handles one acoustic speaker per request.
- A known role requires supporting utterance IDs from that same speaker.
- At most three role-evidence IDs are accepted.
- Duplicate or nonexistent evidence IDs are rejected.
- Invalid responses leave the role unknown.

Speaker numbering itself never establishes a role: `speaker_0` does not automatically mean doctor.

## 3. Clinical term-matching rules

The rule-augmented generation approach uses a small clinical lexicon:

| Category | Currently configured terms |
|---|---|
| Symptoms | Shortness of breath, chest pain, nasal congestion, abdominal pain, sore throat, swelling, nausea, vomiting, cough, fever, headache, pain, fatigue, dizziness |
| Conditions | Congestive heart failure, heart failure, hypertension, high blood pressure, diabetes, depression, asthma |
| Findings | Blood pressure, pitting edema, edema, murmur, lungs, heart exam, cholesterol |
| Procedures | Echocardiogram, lipid panel, mammogram, lab test, X-ray |
| Allergies | Allergy, allergies |
| Medications | Names and aliases loaded from the medication lookup table |

Matching follows these rules:

- Match case-insensitively.
- Match complete terms rather than arbitrary substrings.
- Resolve matches in text order.
- Prefer the longer match when two matches begin at the same position.
- Discard overlapping mentions already covered by an accepted match.

For example, **“congestive heart failure”** should not also produce a second overlapping **“heart failure”** candidate.

This is **dictionary-and-pattern extraction**, not a trained clinical NER model. An unfamiliar term can be missed entirely. That is why the dry-eye example produced **zero candidates**.

## 4. Clause and assertion rules

Before assigning an assertion, we identify a local clause using:

- `.`, `!`, `?`, `;`
- `but`
- `however`
- `although`

The extractor examines up to **100 preceding characters within that clause**, plus certain following expressions.

Assertion rules are applied in this exact priority:

| Priority | Assigned assertion | Recognized cues |
|---|---|---|
| 1 | **Absent** | Preceding `no`, `not`, `never`, `denies`, `without`, `negative for`, `free of`, `absent`, or `n't`; following `is absent` / `are absent` |
| 2 | **Uncertain** | `possible`, `possibly`, `may`, `might`, `could`, `suspected`, `uncertain`, `question of`, `rule out`, `unclear`; certain following modal expressions or a question mark |
| 3 | **Historical** | `history of`, `past medical history`, `medical history`, `past history`, `historically`, `previously`, `prior`, `last week/month/year`, `resolved`, `used to`, `had` |
| 4 | **Present** | Default when none of the preceding rules matches |

For example:

```text
“No fever, but a headache.”
```

The clause boundary at **“but”** helps prevent the negation attached to fever from also negating headache.

These are local heuristics. They do not fully resolve complex negation, family history, hypothetical situations or multiple people mentioned in one sentence. When several cues apply, the first matching assertion rule wins.

## 5. SOAP-section assignment rules

Each extracted candidate receives a **section hint**, using this priority:

| Priority | Condition | Section hint |
|---|---|---|
| 1 | Speaker is the patient | Subjective |
| 2 | Clause contains a plan/action cue | Plan |
| 3 | Examination/result cues match | Objective |
| 4 | Candidate is a historical condition | Subjective |
| 5 | Assessment cues match | Assessment |
| 6 | Doctor mentions a condition | Assessment |
| 7 | Nothing matches | Unknown |

Plan cues include:

`plan`, `start`, `continue`, `increase`, `decrease`, `stop`, `order`, `repeat`, `schedule`, `recommend`, `advise`, `follow-up`, `record`, `monitor`, `take`.

Objective cues include examination, vitals, measurements, results, “showed,” “shows” and auscultation-related wording.

Assessment cues include diagnosis-related wording, “impression,” “due to,” “consistent with” and “from a … standpoint.”

**These are hints, not clinically verified section labels.** For example, the patient-first rule overrides subsequent plan cues. The generation model still receives the original dialogue for context.

## 6. Medication normalization and nearby-dose rules

The current medication table contains these mappings:

| Heard form | Normalized candidate |
|---|---|
| `paracetemol` | paracetamol |
| acetaminophen | paracetamol |
| paracetamol | paracetamol |
| lisinopril | lisinopril |
| Lasix | furosemide |
| furosemide | furosemide |

These are configured aliases, not general-purpose spelling correction.

For a matched medication, the rule extractor searches a window extending:

- **45 characters before** the mention.
- **80 characters after** it.

It attaches the first matching nearby dose expression. Recognized units include `mg`, `mcg`, `g`, `ml` and `unit/units`, with some simple route/frequency expressions.

This does **not** prove that the dose belongs to the correct medication. Nearby medicines or multiple doses can confuse the rule.

## 7. SOAP-generation constraints

The trained Qwen generator is instructed to:

- Produce Subjective, Objective, Assessment and Plan as text sections.
- Use only information supported by the supplied dialogue.
- Keep patient-reported information separate from examination findings.
- Avoid inventing diagnoses, findings or treatment.
- Leave a section empty when unsupported.

The rule-augmented variant additionally receives extracted candidates as a checklist, while being instructed to rely on the dialogue for meaning.

Python checks the required output structure. **Whether the model obeyed the medical-content instructions must be assessed afterward.**

The rules do not manually compose the final note: the trained LoRA adapter participates in generation.

## 8. Note-span and evidence-linking rules

For post-generation auditing:

- Preserve the original generated note.
- Split it deterministically into fixed spans.
- Retain the section and original character offsets.
- Check that every non-whitespace part of the note is accounted for.
- Do not silently rewrite or drop statements.

The span splitter uses newlines and sentence punctuation followed by whitespace and a capital letter. Decimal points are retained, but abbreviation fragments and compound assertions can still occur.

Evidence selection is model-based, with fixed constraints:

- Select only existing source utterance IDs.
- Reject duplicate IDs.
- Accept at most six final evidence IDs per span.
- Copy source quotations directly in Python.
- Record their exact source offsets.

For the latest audio demo, all source utterances are examined in **24-utterance pages**. Candidate IDs are combined and narrowed to the final selection. This paging extension was not the protocol used for the earlier ten-note experiment.

The demo permits one bounded retry for malformed or overlong selection responses. An empty bare array is recognized only as an empty evidence selection; non-empty arrays are not automatically accepted.

These corrections concern **response formatting**, not obtaining a favorable support verdict.

## 9. Semantic-verification instructions

The verifier is instructed to consider:

- Negation.
- Uncertainty.
- Historical versus current information.
- Speaker attribution.
- Questions versus confirmed answers.
- Dose, route, frequency and time.
- Whether every component of a compound statement is supported.

It returns:

| Outcome | Meaning |
|---|---|
| Supported | Evidence establishes the statement |
| Unsupported | Evidence does not establish it |
| Contradicted | Evidence explicitly conflicts |
| Uncertain | Relationship is ambiguous |
| Invalid evidence | Citation/quotation checks failed |
| Unresolved | A technical or response-validation failure occurred |

The first four are **model judgments**. The final two are implementation/error states.

We do not have a deterministic rule that guarantees correct question interpretation. The controlled chest-pain example demonstrated that the model can still mistake a question for a confirmed symptom.

## 10. Numeric-alert and approval rules

The current audit’s numeric rule is essentially:

```text
Numbers present in the note span
minus
Numbers present in the cited source text
=
Numeric review alerts
```

It compares digit-based integer/decimal tokens. It does not validate:

- Which number belongs to which medication.
- Sign interpretation.
- Unit equivalence.
- Dosing frequency.
- Clinical ranges or appropriateness.

Our example exposed a false alarm: the digit in **“Problem #1”** triggered an alert.

A span clears automatic checks only if:

```text
verdict is supported AND no numeric alert exists
```

A note clears automatic checks only if every span clears them.

**Clinician approval remains pending regardless of automatic clearance.** The current post-generation audit does not automatically delete or rewrite flagged statements.

## 11. Older or optional rules—not all used in the completed demo

| Mechanism | Implemented behavior | Current limitation |
|---|---|---|
| Disfluency normalization | Remove configured whole-term fillers: `um`, `uh`, `erm`, `er` | Used in the older pipeline; raw text is retained |
| Abbreviation expansion | `bd/bid → twice daily`, `od → once daily`, `tds → three times daily`, `prn → as needed` | Context-free mappings can be ambiguous |
| Dose-range checking | Compare configured drug/dose expressions against local ranges; convert compatible mass units | **The range table is empty**, so no clinical range validation is currently supplied |
| Terminology linking | Exact normalized lookup; prefer RxNorm for drugs and UMLS for symptoms/conditions; return linked, ambiguous or not found | **The terminology table is empty**; we cannot claim established terminology coverage |
| Omission checking | Search for an extracted concept and assertion cues within a nearby text window | Lexical heuristic in the older evidence-cited pipeline, not measured omission recall in the demo |
| Draft revision | Older pipeline can request corrections for unsupported claims, omissions or dosage warnings; default maximum two drafts | Separate from the current audit, which preserves the note |
| Translation | Ask the model to preserve names, numbers, doses and frequency; require non-empty translated text | Optional and not validated by the English demonstration |

The older omission checker uses approximately **60 characters around the first concept match** to look for assertion cues. It can flag paraphrases or complex contexts incorrectly.

## 12. Dataset, training and evaluation rules

The project also has rules controlling the experiments:

- Separate training, validation and test encounters.
- Check duplicate IDs, normalized transcripts and related metadata IDs during preparation.
- Use seed 42 for the recorded splits.
- For BeTraC-2000, enforce limits of **2,200 transcript tokens**, **700 reference/serialized-target tokens**, and **4,096 tokens for the complete training sequence**.
- Require examples to fit both generation approaches without automatic truncation.
- Select the first eligible records before the seeded split; this introduces selection bias and is disclosed.
- Match adapters to their exact task, base checkpoint and revision.
- Select checkpoints using validation performance rather than training loss alone.

The new language-balanced ASR sampler allocates approximately equal sample quotas per language and cycles through each language’s samples before repeating them. It is implemented, but its new full training experiment has not produced the reported results.

For evaluation:

- **ASR numeric-safe normalization** preserves decimal/sign/fraction-related punctuation, standardizes digit forms and retains Indic marks. It changes scoring text, not the saved raw transcript.
- This ASR scoring normalization is separate from the simpler note-audit numeric alert.
- The headline Qwen7B score is the mean of the four section-level ROUGE-L F1 scores.
- Structurally invalid generations receive zero in the full-test headline score.
- Valid-only scores are supplementary because successful subsets differ.
- Failed runs, unfavorable results and unresolved cases remain recorded.

In the working example, these distinctions matter: the rule extractor found **zero candidates**, the model judged **23 spans supported**, and a simple numeric rule still raised **one formatting alert**. Those are three different outcomes—not interchangeable measures of clinical correctness.

## 13. Reference-note mapping heuristics

These rules prepare training/evaluation targets from the dataset's existing
reference notes. They are distinct from HYBRID extraction of transcript facts.
Implementation: `src/voice_to_soap/aci_soap.py::split_note_into_soap`.

1. Normalize heading lines by removing Markdown decorations, bullets, numeric
   prefixes and trailing colons, then compare case-insensitively.
2. Map history, chief complaint, medications and allergies to Subjective;
   examination, vitals, labs and imaging to Objective; assessment, impression
   and diagnosis to Assessment; instructions, orders and disposition to Plan.
3. For a combined Assessment and Plan block, start in Assessment mode. Explicit
   Assessment/Plan labels change mode, and a Problem-number line resets it to
   Assessment. Split content using punctuation-based sentence boundaries.
   Action cues such as recommend, start, continue, prescribe, order, follow-up,
   return in and monitor send matching sentences to Plan; explicit Plan mode
   sends subsequent sentences there until another recognized mode switch.
4. Assign pre-heading text to Subjective with a warning. Join multiple blocks
   for the same section; leave unsupported sections empty. Reject notes with
   no usable content under recognized headings. Preserve original references
   and mapping warnings during data preparation.

These section assignments are not clinician-adjudicated gold labels. Action
words can occur in history rather than plans, and sentence/heading rules can
misassign material. ROUGE-L measures agreement with these mapped synthetic
targets, not independent clinical correctness. Both generation adapters use
the same mapped targets; the reference note is not a generation input.
