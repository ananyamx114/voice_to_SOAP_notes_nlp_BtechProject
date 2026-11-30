# Working example: English audio → SOAP note → evidence audit

Run date: 30 November 2026. Actual executed outputs; no reference transcript or reference note was used as an inference input.

## Overall result

**The end-to-end example ran successfully. All 23 note spans were model-assessed as supported. One numeric review alert remains; this is not clinician approval.**

| Stage | Actual result |
|---|---|
| Audio | Complete 240.85-second synthetic doctor–patient consultation in English |
| Preparation | Mono, 16 kHz PCM audio; source timeline preserved |
| Speech detection | 83 real Silero VAD intervals |
| ASR | Full Whisper Large-v3 + selected epoch-12 LoRA; 707 timestamped chunks; 172.88 seconds processing |
| Acoustic diarization | 32 segments, two assumed speakers; 228.55 seconds processing |
| Source utterances | 134 groups retaining original word IDs and audio times |
| Roles | 58 doctor groups, 63 patient groups, 13 unknown groups |
| Rule-based extraction | Executed; 0 candidates for this case |
| SOAP generation | Full FP16 Qwen2.5-7B with the trained transcript-conditioned LoRA adapter |
| Evidence audit | 23 supported, 0 uncertain, 0 unsupported, 0 contradicted, 0 technically unresolved |
| Numeric check | 1 alert: the formatting label “Problem #1”, not a confirmed dosage error |
| Approval | Automatic checks not fully clear; clinician approval pending |
| Cloud resources | Verified backup downloaded; Kaggle GPU session released |

## 1. Input audio

- Sample: `betrac-dev-dialog_0060_0121`.
- Dataset: [BeTraC 2026 Synth-DoPaCo](https://huggingface.co/datasets/BeTraC/betrac-2026), official dev source; CC BY 4.0.
- Topic: dry eyes. This is a complete synthetic consultation, not a real patient visit.
- Selected for English language, focused topic and shorter duration among the two available full BeTraC dev consultations. Previously inspected; not an untouched test.
- Original audio (local dataset, excluded from Git): `data/processed/betrac-smoke/dialog_0060_0121.opus`.
- Prepared audio (local execution artifact, excluded from Git): `.local/audio-demo-20261130/prepared.wav`.
- Original audio SHA256: `d262dd7ec25bed97077bb81074b1860f9c7fe405e9bac7acb523966bbb8a84d5`.
- Prepared audio SHA256: `36486cb99e97d416318fd2313166535aa9a1681b559f018193677842c7b4ee49`.

## 2. Audio preparation and speech detection

- Source decoder sample rate: 48000 Hz; prepared sample rate: 16000 Hz.
- Channels: 1 → 1.
- Prepared duration: 240.849875 seconds.
- Peak amplitude: 0.921016; clipped sample fraction: 0.000000.
- Silero speech intervals: 83; total detected speech: 212.90 seconds.
- The full source audio is preserved; ASR timestamps are mapped back to the source timeline.
- VAD settings: threshold 0.5; minimum speech 250 ms; minimum silence 100 ms; padding 100 ms.

## 3. Speech recognition

- Model: `openai/whisper-large-v3` at `06f233fe06e710322aca913c1bc4249a0d71fce1`.
- Adapter: selected epoch 12; full model, no quantization.
- Adapter SHA256: `0be58d5beb9c0f70f781cede004a7213abcf472c4313f1b9666293b35a397dbb`.
- Device: Apple MPS; FP16. Sequential long-form decoding, beam 1, word timestamps, seed 42.
- Inference time: 172.88 seconds; real-time factor: 0.7178.
- Output chunks: 707; timestamp warnings: 0.
- The ASR manifest had empty transcript/reference-note fields. Reference text was used only afterward in a separate analysis.

### Post-inference reference comparison

- Numeric-safe WER: **6.38%**; CER: **3.72%**.
- Substitutions: 23; deletions: 21; insertions: 2.
- This is one previously inspected example. It does not replace the published multi-recording ASR results or establish clinical accuracy.

## 4. Acoustic speakers, source IDs and roles

- Diarization model: `pyannote/speaker-diarization-community-1` at `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`.
- Real acoustic inference ran locally on CPU in an isolated pyannote environment. `num_speakers=2` was explicitly assumed for this two-person conversation.
- Output: 32 exclusive speaker intervals; runtime 228.55 seconds.
- Timestamped ASR chunks have W IDs; grouped source utterances have U IDs. Every original word is linked exactly once.
- Roles were interpreted by the unadapted Qwen7B, one acoustic speaker per request. No gold speaker labels were supplied.
- 13 source groups remain unknown. Acoustic speaker numbering is not itself a doctor/patient label.

| Acoustic label | Model role | Cited role evidence | Model explanation |
|---|---|---|---|
| speaker_0 | doctor | U1 | Greeting and introduction |
| speaker_1 | patient | U7, U23, U91 | Symptoms and history answers from U7, U23, U91 indicate patient role. |

## 5. Rule-based clinical candidates

**The extractor returned zero candidates for this eye-related consultation.** The current lexical dictionaries do not cover its principal eye-specific terminology. This is a real coverage limitation, not a successful extraction example.
The generation variant is transcript-conditioned: it uses the ASR dialogue, not rule candidates. The audit checks the actual source utterances, so it does not depend on a non-empty candidate list.

## 6. Original generated SOAP note

- Generator: `Qwen/Qwen2.5-7B-Instruct` at `a09a35458c702b33eeacc393d103063234e8bc28`.
- Trained adapter: transcript-conditioned LoRA, rank 8, selected update 4800 after three epochs.
- Adapter SHA256: `b5208b88340a21477675373e32cce075b6f9f308634a31fb38471bcd54b38922`.
- Full FP16 weights across two Kaggle Tesla T4 cards; no quantization. Role assignment and audit disable the SOAP adapter and use the base model.
- Note generation: deterministic, seed 42, maximum 2,048 new tokens. This differs from the 1,024-token budget in the 200-example benchmark.
- The original note was generated once and preserved unchanged while the audit interface was repaired. No favorable regenerated note was selected.
- Original note file SHA256: `9b3ce987e4a21154fb7ec3c4eaef62de6408a9f214a234e92c4b70304f38ded9`.
- Original spelling and formatting are retained below. A model support judgment is not a clinical correctness guarantee.

### Subjective

```text
- **Chief Complaint (CC):** Eye dryness
- **History of Present Illness (HPI):**
  - Patient reports eyes feeling dry for "a few months, maybe longer"
  - Symptoms started slowly as "a little scratchy" and progressed to "real dry"
  - Both eyes affected equally
  - Eyes are uncomfortable
  - Dryness worsens with wind
  - Symptoms interfere with vision and work performance
  - Patient keeps eyes wet before symptoms worsen
  - Previously used eyedrops once long ago without benefit
  - Initially attributed symptoms to old age
  - Occupation: cement mason/concrete finisher, outdoor work for long time
  - Works in dust and sun
  - Patient states "dust and stuff can't be helping"
  - Patient finds sitting up straight difficult but manageable
```

### Objective

```text
- **Eyes:** Corneas appear dry; Mild conjunctival injection observed; Pengecula present bilaterally
```

### Assessment

```text
Problem #1: Dry eye syndrome**
Sun damage to ocular surface causing dryness and pengeculae; Condition not serious currently but can worsen and affect vision if untreated
```

### Plan

```text
- Protect eyes from sun: wear sunglasses even on cloudy days and wide-brimmed hat
    - Prescribe artificial tears (simple, non-prescription, preservative-free)
    - Use four times daily even if eyes don't feel dry; consistent use is key
    - Will help keep eyes lubricated and manage symptoms
    - Revisit if no improvement in two weeks
```

## 7. Source-linked verification

- Python divided the unchanged note into 23 fixed spans with section-specific character offsets.
- The unadapted full Qwen7B examined all 134 source utterances in 24-utterance pages. Candidate IDs were combined, with at most six final source IDs per span.
- Python checked IDs and copied full source quotations. A separate base-model call judged support using the cited full utterances and their speaker roles.
- Empty-page responses have an explicit no-evidence representation. One bounded formatting retry is permitted for invalid source-list output; raw responses and initial errors remain recorded.
- Semantic verdicts were not retried to obtain favorable results. The original generated note was never rewritten.
- Final result: all 23 spans model-supported, no unresolved technical failures; one separate numeric alert remains.
- The numeric rule flagged the digit `1` in `Problem #1: Dry eye syndrome**`. This is a formatting-related alert, not a confirmed drug/dose error.
- The same base model selects evidence and judges support. It can make correlated mistakes. Every note remains pending clinician approval.

### Full per-span results

#### C1 — subjective — supported

```text
- **Chief Complaint (CC):** Eye dryness
```
- Note character offsets: [0, 39).
- Numeric flags: none.
- Model explanation: The patient's statements about feeling 'real dry' and making it hard to see, especially when working, strongly support the chief complaint of eye dryness. The doctor's observation that the corneas are 'a bit dry' further corroborates this claim.

**U8 — patient — audio 9.62–11.12 s — quote characters [0, 19)**

> They feel real dry.

**U24 — patient — audio 36.50–38.34 s — quote characters [0, 21)**

> Now, it's… well, dry.

**U35 — patient — audio 51.76–55.50 s — quote characters [0, 60)**

> Makes it hard to see sometimes, especially when I’m working.

**U81 — doctor — audio 125.84–129.40 s — quote characters [0, 46)**

> Okay, your corneas are a bit dry, as expected.

#### C2 — subjective — supported

```text
- **History of Present Illness (HPI):**
```
- Note character offsets: [40, 79).
- Numeric flags: none.
- Model explanation: The patient provided information about the duration of their symptoms ('A few months, I guess.'), the onset of the condition ('It started slow, just a little scratchy.'), and their occupation ('Cement mason, concrete finisher.'). This information supports the presence of a History of Present Illness section in the subjective portion of the medical record.

**U17 — patient — audio 24.78–26.90 s — quote characters [0, 22)**

> A few months, I guess.

**U23 — patient — audio 33.88–36.50 s — quote characters [0, 40)**

> It started slow, just a little scratchy.

**U44 — patient — audio 65.54–67.84 s — quote characters [0, 32)**

> Cement mason, concrete finisher.

#### C3 — subjective — supported

```text
- Patient reports eyes feeling dry for "a few months, maybe longer"
```
- Note character offsets: [82, 149).
- Numeric flags: none.
- Model explanation: The patient's reported duration of eye dryness ('a few months, maybe longer') is directly stated in the provided full utterances.

**U17 — patient — audio 24.78–26.90 s — quote characters [0, 22)**

> A few months, I guess.

**U18 — patient — audio 26.90–28.22 s — quote characters [0, 13)**

> Maybe longer.

#### C4 — subjective — supported

```text
- Symptoms started slowly as "a little scratchy" and progressed to "real dry"
```
- Note character offsets: [152, 229).
- Numeric flags: none.
- Model explanation: The patient's statements in the cited full utterances directly support the claim. The patient first describes the initial symptom as 'a little scratchy' and then progresses to describe it as 'real dry', especially under certain conditions.

**U23 — patient — audio 33.88–36.50 s — quote characters [0, 40)**

> It started slow, just a little scratchy.

**U24 — patient — audio 36.50–38.34 s — quote characters [0, 21)**

> Now, it's… well, dry.

**U25 — patient — audio 38.34–40.04 s — quote characters [0, 25)**

> Real dry, especially when

#### C5 — subjective — supported

```text
- Both eyes affected equally
```
- Note character offsets: [232, 260).
- Numeric flags: none.
- Model explanation: The patient explicitly stated 'Both of them.' in response to the doctor's question about whether the condition affects both eyes. This directly supports the claim that both eyes are affected equally.

**U31 — doctor — audio 44.90–47.50 s — quote characters [0, 33)**

> And is it both eyes, or just one?

**U32 — patient — audio 48.28–49.10 s — quote characters [0, 13)**

> Both of them.

#### C6 — subjective — supported

```text
- Eyes are uncomfortable
```
- Note character offsets: [263, 287).
- Numeric flags: none.
- Model explanation: The patient reported that their eyes feel 'real dry' (U8), which indicates discomfort. The doctor also mentioned that the dryness is likely to continue and that the patient will need to use something regularly (U126, U127), further supporting the claim that the eyes are uncomfortable.

**U8 — patient — audio 9.62–11.12 s — quote characters [0, 19)**

> They feel real dry.

**U36 — patient — audio 55.50–57.28 s — quote characters [0, 30)**

> Gotta keep them wet, you know?

**U97 — doctor — audio 165.00–168.14 s — quote characters [0, 61)**

> It’s not serious right now, but it can get more uncomfortable

**U126 — doctor — audio 217.32–220.14 s — quote characters [0, 50)**

> And you’ll need to use them regularly, Mr. pipolo.

**U127 — doctor — audio 220.14–222.80 s — quote characters [0, 40)**

> It’s not a one -time fix, unfortunately.

**U128 — doctor — audio 222.80–224.96 s — quote characters [0, 44)**

> The dryness is likely to continue, and these

#### C7 — subjective — supported

```text
- Dryness worsens with wind
```
- Note character offsets: [290, 317).
- Numeric flags: none.
- Model explanation: The patient's statement 'Real dry, especially when wind blows' directly supports the claim that dryness worsens with wind.

**U25 — patient — audio 38.34–40.04 s — quote characters [0, 25)**

> Real dry, especially when

**U27 — patient — audio 40.16–41.10 s — quote characters [0, 11)**

> wind blows.

#### C8 — subjective — supported

```text
- Symptoms interfere with vision and work performance
```
- Note character offsets: [320, 373).
- Numeric flags: none.
- Model explanation: The patient's statement that 'Makes it hard to see sometimes, especially when I’m working' directly supports the claim that symptoms interfere with vision. Additionally, the doctor's statement 'even affect your vision if we don’t manage it' further reinforces this by indicating that the condition can impact vision.

**U35 — patient — audio 51.76–55.50 s — quote characters [0, 60)**

> Makes it hard to see sometimes, especially when I’m working.

**U99 — doctor — audio 168.46–170.76 s — quote characters [0, 46)**

> even affect your vision if we don’t manage it.

#### C9 — subjective — supported

```text
- Patient keeps eyes wet before symptoms worsen
```
- Note character offsets: [376, 423).
- Numeric flags: none.
- Model explanation: The patient explicitly stated 'Gotta keep them wet, you know?' and 'Before it gets bad.' which supports the claim that the patient keeps their eyes wet to prevent symptoms from worsening.

**U36 — patient — audio 55.50–57.28 s — quote characters [0, 30)**

> Gotta keep them wet, you know?

**U37 — patient — audio 57.28–58.50 s — quote characters [0, 19)**

> Before it gets bad.

#### C10 — subjective — supported

```text
- Previously used eyedrops once long ago without benefit
```
- Note character offsets: [426, 482).
- Numeric flags: none.
- Model explanation: The patient's statement 'Some eyedrops once A long time ago' and 'Didn’t seem to do much' directly supports the claim that they previously used eyedrops once long ago without benefit.

**U54 — patient — audio 83.38–86.20 s — quote characters [0, 35)**

> Some eyedrops once A long time ago.

**U55 — patient — audio 86.20–87.42 s — quote characters [0, 23)**

> Didn’t seem to do much.

#### C11 — subjective — supported

```text
- Initially attributed symptoms to old age
```
- Note character offsets: [485, 527).
- Numeric flags: none.
- Model explanation: The patient explicitly stated 'Thought it was just old age, you know?', which directly supports the claim that the initial attribution of symptoms was to old age.

**U59 — patient — audio 92.32–94.20 s — quote characters [0, 38)**

> Thought it was just old age, you know?

#### C12 — subjective — supported

```text
- Occupation: cement mason/concrete finisher, outdoor work for long time
```
- Note character offsets: [530, 602).
- Numeric flags: none.
- Model explanation: The patient explicitly stated they are a cement mason/concrete finisher who works outside most of the time. Additionally, the patient mentioned working in the sun for a long time, which aligns with the outdoor nature of their occupation.

**U44 — patient — audio 65.54–67.84 s — quote characters [0, 32)**

> Cement mason, concrete finisher.

**U45 — patient — audio 67.84–69.10 s — quote characters [0, 16)**

> Outside, mostly.

**U50 — doctor — audio 74.14–75.92 s — quote characters [0, 21)**

> Cement work outdoors.

**U90 — patient — audio 148.66–151.78 s — quote characters [0, 47)**

> Been working in the sun for… well, a long time.

#### C13 — subjective — supported

```text
- Works in dust and sun
```
- Note character offsets: [605, 628).
- Numeric flags: none.
- Model explanation: The patient mentions working in the sun for a long time, and the doctor confirms that cement work outdoors involves sun exposure. This supports the claim that the treatment or condition works in dust and sun.

**U90 — patient — audio 148.66–151.78 s — quote characters [0, 47)**

> Been working in the sun for… well, a long time.

**U50 — doctor — audio 74.14–75.92 s — quote characters [0, 21)**

> Cement work outdoors.

**U85 — doctor — audio 137.94–140.02 s — quote characters [0, 32)**

> Pretty common with sun exposure.

#### C14 — subjective — supported

```text
- Patient states "dust and stuff can't be helping"
```
- Note character offsets: [631, 681).
- Numeric flags: none.
- Model explanation: The patient explicitly states 'Dust and stuff. That can’t be helpin', I reckon.' which directly supports the claim that dust and other irritants are not helpful.

**U46 — patient — audio 69.10–70.50 s — quote characters [0, 15)**

> Dust and stuff.

**U47 — patient — audio 70.50–72.16 s — quote characters [0, 32)**

> That can’t be helpin', I reckon.

#### C15 — subjective — supported

```text
- Patient finds sitting up straight difficult but manageable
```
- Note character offsets: [684, 744).
- Numeric flags: none.
- Model explanation: The patient explicitly states that sitting up straight is 'Sure, straight up' and 'Not as easy as it used to be, but I can manage', which aligns with the claim.

**U65 — patient — audio 105.44–107.22 s — quote characters [0, 18)**

> Sure, straight up.

**U66 — patient — audio 107.22–109.86 s — quote characters [0, 47)**

> Not as easy as it used to be, but I can manage.

#### C16 — objective — supported

```text
- **Eyes:** Corneas appear dry; Mild conjunctival injection observed; Pengecula present bilaterally
```
- Note character offsets: [0, 99).
- Numeric flags: none.
- Model explanation: The full utterances from the doctor explicitly mention that the corneas appear dry, there is mild conjunctival injection, and there is pengecula present bilaterally, which aligns with the claim.

**U81 — doctor — audio 125.84–129.40 s — quote characters [0, 46)**

> Okay, your corneas are a bit dry, as expected.

**U82 — doctor — audio 129.40–132.96 s — quote characters [0, 63)**

> There’s some mild conjunctival injection, but nothing alarming.

**U83 — doctor — audio 132.96–136.02 s — quote characters [0, 48)**

> I’m also seeing a bit of pengecula on both eyes.

#### C17 — assessment — supported

```text
Problem #1: Dry eye syndrome**
```
- Note character offsets: [0, 30).
- Numeric flags: 1.
- Model explanation: The claim is supported by multiple statements in the dialogue. The doctor mentions 'Dry eyes' and later states that the patient's corneas are 'a bit dry, as expected.' The doctor also advises the patient to use eye drops four times a day, indicating the management of dry eye syndrome.

**U13 — doctor — audio 17.76–19.02 s — quote characters [0, 9)**

> Dry eyes.

**U24 — patient — audio 36.50–38.34 s — quote characters [0, 21)**

> Now, it's… well, dry.

**U81 — doctor — audio 125.84–129.40 s — quote characters [0, 46)**

> Okay, your corneas are a bit dry, as expected.

**U106 — doctor — audio 180.30–183.42 s — quote characters [0, 60)**

> Use them four times a day, even if your eyes don’t feel dry.

**U126 — doctor — audio 217.32–220.14 s — quote characters [0, 50)**

> And you’ll need to use them regularly, Mr. pipolo.

**U133 — doctor — audio 231.86–235.86 s — quote characters [0, 67)**

> We can revisit this if it’s not working, but consistent use is key.

#### C18 — assessment — supported

```text
Sun damage to ocular surface causing dryness and pengeculae; Condition not serious currently but can worsen and affect vision if untreated
```
- Note character offsets: [31, 169).
- Numeric flags: none.
- Model explanation: The doctors' statements in the cited full utterances support the claim that sun damage to the ocular surface can cause dryness and pterygia, and that while the condition is not serious at present, it can worsen and affect vision if left untreated. The doctors also advise protecting the eyes from the sun using sunglasses and hats.

**U85 — doctor — audio 137.94–140.02 s — quote characters [0, 32)**

> Pretty common with sun exposure.

**U97 — doctor — audio 165.00–168.14 s — quote characters [0, 61)**

> It’s not serious right now, but it can get more uncomfortable

**U99 — doctor — audio 168.46–170.76 s — quote characters [0, 46)**

> even affect your vision if we don’t manage it.

**U102 — doctor — audio 172.48–174.22 s — quote characters [0, 31)**

> protect your eyes from the sun.

**U103 — doctor — audio 174.22–176.58 s — quote characters [0, 42)**

> That means sunglasses even on cloudy days.

**U104 — doctor — audio 176.58–178.18 s — quote characters [0, 22)**

> And a hat with a brim.

#### C19 — plan — supported

```text
- Protect eyes from sun: wear sunglasses even on cloudy days and wide-brimmed hat
```
- Note character offsets: [0, 81).
- Numeric flags: none.
- Model explanation: The doctor explicitly stated that protecting eyes from the sun involves wearing sunglasses even on cloudy days and using a hat with a brim, which aligns with the claim.

**U100 — doctor — audio 170.76–172.38 s — quote characters [0, 37)**

> First, and most importantly, you need

**U102 — doctor — audio 172.48–174.22 s — quote characters [0, 31)**

> protect your eyes from the sun.

**U103 — doctor — audio 174.22–176.58 s — quote characters [0, 42)**

> That means sunglasses even on cloudy days.

**U104 — doctor — audio 176.58–178.18 s — quote characters [0, 22)**

> And a hat with a brim.

#### C20 — plan — supported

```text
- Prescribe artificial tears (simple, non-prescription, preservative-free)
```
- Note character offsets: [86, 160).
- Numeric flags: none.
- Model explanation: The doctor explicitly stated 'I’m going to prescribe you some artificial tears' and provided details about the usage frequency and preservative-free requirement, which aligns with the claim.

**U86 — doctor — audio 140.02–143.90 s — quote characters [0, 77)**

> They aren’t causing any immediate problems, but we need to protect your eyes.

**U105 — doctor — audio 178.18–180.30 s — quote characters [0, 49)**

> I’m going to prescribe you some artificial tears.

**U106 — doctor — audio 180.30–183.42 s — quote characters [0, 60)**

> Use them four times a day, even if your eyes don’t feel dry.

**U107 — doctor — audio 183.42–184.98 s — quote characters [0, 32)**

> It'll help keep them lubricated.

**U108 — doctor — audio 184.98–185.84 s — quote characters [0, 22)**

> We’ll start with that.

**U125 — doctor — audio 212.56–217.32 s — quote characters [0, 77)**

> I’ll write down a brand name for you, but any preservative -free one will do.

#### C21 — plan — supported

```text
- Use four times daily even if eyes don't feel dry; consistent use is key
```
- Note character offsets: [165, 238).
- Numeric flags: none.
- Model explanation: The doctor explicitly stated 'Use them four times a day, even if your eyes don’t feel dry.' and also emphasized the importance of consistent use in the subsequent statements.

**U36 — patient — audio 55.50–57.28 s — quote characters [0, 30)**

> Gotta keep them wet, you know?

**U37 — patient — audio 57.28–58.50 s — quote characters [0, 19)**

> Before it gets bad.

**U106 — doctor — audio 180.30–183.42 s — quote characters [0, 60)**

> Use them four times a day, even if your eyes don’t feel dry.

**U107 — doctor — audio 183.42–184.98 s — quote characters [0, 32)**

> It'll help keep them lubricated.

**U126 — doctor — audio 217.32–220.14 s — quote characters [0, 50)**

> And you’ll need to use them regularly, Mr. pipolo.

**U133 — doctor — audio 231.86–235.86 s — quote characters [0, 67)**

> We can revisit this if it’s not working, but consistent use is key.

#### C22 — plan — supported

```text
- Will help keep eyes lubricated and manage symptoms
```
- Note character offsets: [243, 295).
- Numeric flags: none.
- Model explanation: The doctor explicitly stated that the treatment will help keep eyes lubricated and manage symptoms in the plan section.

**U107 — doctor — audio 183.42–184.98 s — quote characters [0, 32)**

> It'll help keep them lubricated.

**U130 — doctor — audio 225.06–226.74 s — quote characters [0, 25)**

> help manage the symptoms.

**U133 — doctor — audio 231.86–235.86 s — quote characters [0, 67)**

> We can revisit this if it’s not working, but consistent use is key.

#### C23 — plan — supported

```text
- Revisit if no improvement in two weeks
```
- Note character offsets: [300, 340).
- Numeric flags: none.
- Model explanation: The doctor's statements indicate that they will revisit the treatment plan if there is no improvement within a couple of weeks. Specifically, the doctor mentions 'If it doesn’t improve in a couple of weeks, we can discuss other options' and 'We can revisit this if it’s not working'. These statements directly support the claim.

**U109 — doctor — audio 185.84–188.96 s — quote characters [0, 73)**

> If it doesn’t improve in a couple of weeks, we can discuss other options.

**U126 — doctor — audio 217.32–220.14 s — quote characters [0, 50)**

> And you’ll need to use them regularly, Mr. pipolo.

**U133 — doctor — audio 231.86–235.86 s — quote characters [0, 67)**

> We can revisit this if it’s not working, but consistent use is key.

## 8. Execution issues and recovery

- Initial Kaggle environment creation failed at ensurepip; corrected using an isolated environment inheriting existing system packages.
- Initial global role response exceeded its output budget; corrected with bounded per-speaker requests. Invalid role outputs retain unknown labels.
- All-source audit context exceeded T4 activation memory; corrected with paged evidence selection, preserving all source text.
- Bare empty-page lists and overlong source-ID lists caused interface failures; corrected with explicit empty responses and one bounded formatting retry. All earlier failures remain preserved privately.
- The original SOAP note was kept identical across audit resumes. No model training occurred during this example.
- Final backup was checksum-verified locally and the owned Kaggle GPU session was released.
- Final cloud archive SHA256: `aa420c852287e1c3f571c72b3dbca2336ebe82579e1006f9b36836ef37645f75`.
- These integration corrections are separate from the earlier ten-note/V100 audit protocol; do not combine their metrics.

## 9. Complete source utterances and audio links

| ID | Acoustic label | Role | Start (s) | End (s) | ASR word IDs | Actual ASR text |
|---|---|---|---:|---:|---|---|
| U1 | speaker_0 | doctor | 0.600 | 1.740 | W1, W2, W3, W4 | Good morning, Mr. Pippolo. |
| U2 | speaker_0 | doctor | 1.740 | 2.280 | W5 | Welcome. |
| U3 | speaker_0 | doctor | 2.280 | 3.640 | W6, W7, W8, W9 | I’m Dr. Nur -Rubin. |
| U4 | speaker_0 | doctor | 3.640 | 5.100 | W10, W11, W12 | So, what brings |
| U5 | speaker_1 | patient | 5.100 | 6.540 | W13, W14, W15, W16, W17, W18 | you in to see me today? |
| U6 | speaker_1 | patient | 7.280 | 8.360 | W19, W20 | Morning, Doctor? |
| U7 | speaker_1 | patient | 8.360 | 9.620 | W21, W22, W23 | Just… my eyes. |
| U8 | speaker_1 | patient | 9.620 | 11.120 | W24, W25, W26, W27 | They feel real dry. |
| U9 | speaker_1 | patient | 11.120 | 12.820 | W28, W29, W30, W31, W32, W33 | Been that way a bit now. |
| U10 | speaker_1 | patient | 12.820 | 14.020 | W34, W35, W36, W37 | Not fun, you know. |
| U11 | speaker_1 | patient | 14.020 | 16.700 | W38, W39, W40, W41, W42, W43, W44, W45, W46, W47 | I just want to get this sorted if we can. |
| U12 | speaker_0 | doctor | 17.400 | 17.760 | W48 | Right. |
| U13 | speaker_0 | doctor | 17.760 | 19.020 | W49, W50 | Dry eyes. |
| U14 | speaker_0 | doctor | 19.020 | 19.880 | W51 | Okay. |
| U15 | speaker_0 | doctor | 19.880 | 24.160 | W52, W53, W54, W55, W56, W57, W58, W59, W60, W61, W62, W63 | And how long exactly has it been a bit now, Mr. Pippolo? |
| U16 | speaker_1 | patient | 24.600 | 24.780 | W64 | Hm. |
| U17 | speaker_1 | patient | 24.780 | 26.900 | W65, W66, W67, W68, W69 | A few months, I guess. |
| U18 | speaker_1 | patient | 26.900 | 28.220 | W70, W71 | Maybe longer. |
| U19 | speaker_1 | patient | 28.220 | 30.340 | W72, W73, W74, W75, W76 | It’s hard to say, exactly. |
| U20 | speaker_1 | patient | 30.340 | 32.540 | W77, W78, W79, W80, W81, W82, W83, W84 | Time kinda slips away when you get to |
| U21 | unknown | unknown | 32.620 | 32.620 | W85 | be |
| U22 | speaker_1 | patient | 32.620 | 33.880 | W86, W87, W88, W89 | my age, you know? |
| U23 | speaker_1 | patient | 33.880 | 36.500 | W90, W91, W92, W93, W94, W95, W96 | It started slow, just a little scratchy. |
| U24 | speaker_1 | patient | 36.500 | 38.340 | W97, W98, W99, W100 | Now, it's… well, dry. |
| U25 | speaker_1 | patient | 38.340 | 40.040 | W101, W102, W103, W104 | Real dry, especially when |
| U26 | unknown | unknown | 40.160 | 40.160 | W105 | the |
| U27 | speaker_1 | patient | 40.160 | 41.100 | W106, W107 | wind blows. |
| U28 | speaker_1 | patient | 41.100 | 42.700 | W108, W109, W110, W111, W112, W113, W114 | We get a lot of wind here. |
| U29 | speaker_1 | patient | 43.240 | 43.620 | W115 | Yes, |
| U30 | speaker_0 | doctor | 43.620 | 44.900 | W116, W117, W118 | I can imagine. |
| U31 | speaker_0 | doctor | 44.900 | 47.500 | W119, W120, W121, W122, W123, W124, W125, W126 | And is it both eyes, or just one? |
| U32 | speaker_1 | patient | 48.280 | 49.100 | W127, W128, W129 | Both of them. |
| U33 | speaker_1 | patient | 49.100 | 50.500 | W130, W131, W132, W133 | Not much difference, really. |
| U34 | speaker_1 | patient | 50.500 | 51.760 | W134, W135 | Just… uncomfortable. |
| U35 | speaker_1 | patient | 51.760 | 55.500 | W136, W137, W138, W139, W140, W141, W142, W143, W144, W145 | Makes it hard to see sometimes, especially when I’m working. |
| U36 | speaker_1 | patient | 55.500 | 57.280 | W146, W147, W148, W149, W150, W151 | Gotta keep them wet, you know? |
| U37 | speaker_1 | patient | 57.280 | 58.500 | W152, W153, W154, W155 | Before it gets bad. |
| U38 | unknown | unknown | 59.420 | 59.420 | W156 | And |
| U39 | speaker_1 | patient | 59.420 | 61.080 | W157, W158, W159, W160, W161, W162, W163, W164 | what sort of work do you do, Mr. |
| U40 | unknown | unknown | 61.080 | 61.620 | W165 | Pippolo? |
| U41 | unknown | unknown | 62.440 | 63.440 | W166, W167 | Cement work? |
| U42 | unknown | unknown | 63.440 | 64.180 | W168, W169 | Been doing |
| U43 | speaker_1 | patient | 64.180 | 65.540 | W170, W171, W172, W173 | it a long time. |
| U44 | speaker_1 | patient | 65.540 | 67.840 | W174, W175, W176, W177 | Cement mason, concrete finisher. |
| U45 | speaker_1 | patient | 67.840 | 69.100 | W178, W179 | Outside, mostly. |
| U46 | speaker_1 | patient | 69.100 | 70.500 | W180, W181, W182 | Dust and stuff. |
| U47 | speaker_1 | patient | 70.500 | 72.160 | W183, W184, W185, W186, W187, W188 | That can’t be helpin', I reckon. |
| U48 | speaker_1 | patient | 72.160 | 73.180 | W189, W190, W191, W192 | It’s hard work, too. |
| U49 | speaker_0 | doctor | 73.740 | 74.140 | W193 | Right. |
| U50 | speaker_0 | doctor | 74.140 | 75.920 | W194, W195, W196 | Cement work outdoors. |
| U51 | speaker_0 | doctor | 75.920 | 78.760 | W197, W198, W199, W200, W201, W202 | Yes, that certainly could be contributing. |
| U52 | speaker_0 | doctor | 78.760 | 81.800 | W203, W204, W205, W206, W207, W208, W209, W210, W211, W212, W213 | Have you tried anything to help with the dryness so far? |
| U53 | speaker_1 | patient | 81.800 | 83.380 | W214, W215, W216 | Not much used. |
| U54 | speaker_1 | patient | 83.380 | 86.200 | W217, W218, W219, W220, W221, W222, W223 | Some eyedrops once A long time ago. |
| U55 | speaker_1 | patient | 86.200 | 87.420 | W224, W225, W226, W227, W228 | Didn’t seem to do much. |
| U56 | speaker_1 | patient | 87.420 | 89.200 | W229, W230, W231, W232, W233, W234 | Figured it would just go away. |
| U57 | speaker_1 | patient | 89.200 | 90.040 | W235, W236 | It hasn’t. |
| U58 | speaker_1 | patient | 90.260 | 92.320 | W237, W238, W239, W240, W241, W242, W243, W244 | Didn’t want to bother the doctor over nothin. |
| U59 | speaker_1 | patient | 92.320 | 94.200 | W245, W246, W247, W248, W249, W250, W251, W252 | Thought it was just old age, you know? |
| U60 | speaker_0 | doctor | 94.820 | 96.600 | W253, W254, W255, W256, W257, W258, W259 | Well, it’s good you came in now. |
| U61 | speaker_0 | doctor | 96.600 | 97.760 | W260, W261, W262, W263, W264 | We should have a look. |
| U62 | speaker_0 | doctor | 97.760 | 102.300 | W265, W266, W267, W268, W269, W270, W271, W272, W273, W274, W275, W276, W277, W278, W279, W280 | I’m going to do a quick exam of your eyes, just to see what’s going on. |
| U63 | speaker_0 | doctor | 102.300 | 103.760 | W281, W282, W283, W284 | It won’t take long. |
| U64 | speaker_0 | doctor | 103.760 | 105.440 | W285, W286, W287, W288, W289, W290, W291 | Can you sit up straight for me? |
| U65 | speaker_1 | patient | 105.440 | 107.220 | W292, W293, W294 | Sure, straight up. |
| U66 | speaker_1 | patient | 107.220 | 109.860 | W295, W296, W297, W298, W299, W300, W301, W302, W303, W304, W305, W306 | Not as easy as it used to be, but I can manage. |
| U67 | speaker_1 | patient | 109.860 | 110.440 | W307, W308 | Just tell |
| U68 | unknown | unknown | 110.540 | 110.540 | W309 | me |
| U69 | speaker_1 | patient | 110.540 | 111.940 | W310, W311, W312, W313, W314, W315 | what you need me to do. |
| U70 | speaker_1 | patient | 111.940 | 113.320 | W316, W317, W318, W319, W320, W321 | Hurry it up, though, would ya? |
| U71 | speaker_1 | patient | 113.320 | 115.240 | W322, W323, W324, W325, W326 | I got things to do. |
| U72 | speaker_0 | doctor | 116.080 | 116.640 | W327 | Alright. |
| U73 | speaker_0 | doctor | 116.640 | 118.580 | W328, W329, W330, W331 | Just look… straight ahead. |
| U74 | speaker_0 | doctor | 118.580 | 120.700 | W332, W333, W334, W335, W336, W337, W338, W339, W340, W341 | I’m just going to check the back of your eye. |
| U75 | speaker_0 | doctor | 120.700 | 121.700 | W342, W343, W344, W345, W346 | Tell me if the light |
| U76 | unknown | unknown | 121.840 | 121.840 | W347 | is |
| U77 | speaker_0 | doctor | 121.840 | 122.640 | W348, W349 | too bright. |
| U78 | speaker_1 | patient | 122.640 | 123.440 | W350 | Hmm… |
| U79 | speaker_0 | doctor | 123.440 | 124.260 | W351 | Okay. |
| U80 | speaker_0 | doctor | 124.260 | 125.840 | W352, W353, W354, W355, W356 | And now, the left eye. |
| U81 | speaker_0 | doctor | 125.840 | 129.400 | W357, W358, W359, W360, W361, W362, W363, W364, W365 | Okay, your corneas are a bit dry, as expected. |
| U82 | speaker_0 | doctor | 129.400 | 132.960 | W366, W367, W368, W369, W370, W371, W372, W373 | There’s some mild conjunctival injection, but nothing alarming. |
| U83 | speaker_0 | doctor | 132.960 | 136.020 | W374, W375, W376, W377, W378, W379, W380, W381, W382, W383 | I’m also seeing a bit of pengecula on both eyes. |
| U84 | speaker_0 | doctor | 136.020 | 137.940 | W384, W385, W386, W387, W388 | Those are those… yellowish bumps? |
| U85 | speaker_0 | doctor | 137.940 | 140.020 | W389, W390, W391, W392, W393 | Pretty common with sun exposure. |
| U86 | speaker_0 | doctor | 140.020 | 143.900 | W394, W395, W396, W397, W398, W399, W400, W401, W402, W403, W404, W405, W406 | They aren’t causing any immediate problems, but we need to protect your eyes. |
| U87 | speaker_0 | doctor | 143.900 | 145.620 | W407, W408 | Yellow… bumps? |
| U88 | speaker_1 | patient | 145.620 | 147.200 | W409, W410, W411, W412 | Never heard of them. |
| U89 | speaker_1 | patient | 147.200 | 148.660 | W413, W414, W415 | Sun exposure, huh? |
| U90 | speaker_1 | patient | 148.660 | 151.780 | W416, W417, W418, W419, W420, W421, W422, W423, W424, W425 | Been working in the sun for… well, a long time. |
| U91 | speaker_1 | patient | 151.780 | 153.060 | W426, W427, W428, W429, W430 | So, what does that mean? |
| U92 | speaker_1 | patient | 153.540 | 154.860 | W431, W432, W433, W434, W435, W436, W437 | What do I gotta do about it? |
| U93 | speaker_1 | patient | 154.860 | 156.460 | W438, W439, W440, W441, W442 | Just tell me straight, Doctor. |
| U94 | speaker_1 | patient | 156.460 | 158.860 | W443, W444, W445, W446, W447, W448, W449, W450 | I don’t need a lot of fancy words. |
| U95 | speaker_1 | patient | 158.860 | 159.480 | W451 | It |
| U96 | speaker_0 | doctor | 159.480 | 165.000 | W452, W453, W454, W455, W456, W457, W458, W459, W460, W461, W462, W463, W464, W465, W466, W467 | means the sun has damaged the surface of your eyes, causing dryness and those little bumps. |
| U97 | speaker_0 | doctor | 165.000 | 168.140 | W468, W469, W470, W471, W472, W473, W474, W475, W476, W477, W478 | It’s not serious right now, but it can get more uncomfortable |
| U98 | unknown | unknown | 168.460 | 168.460 | W479 | and |
| U99 | speaker_0 | doctor | 168.460 | 170.760 | W480, W481, W482, W483, W484, W485, W486, W487, W488 | even affect your vision if we don’t manage it. |
| U100 | speaker_0 | doctor | 170.760 | 172.380 | W489, W490, W491, W492, W493, W494 | First, and most importantly, you need |
| U101 | unknown | unknown | 172.480 | 172.480 | W495 | to |
| U102 | speaker_0 | doctor | 172.480 | 174.220 | W496, W497, W498, W499, W500, W501 | protect your eyes from the sun. |
| U103 | speaker_0 | doctor | 174.220 | 176.580 | W502, W503, W504, W505, W506, W507, W508 | That means sunglasses even on cloudy days. |
| U104 | speaker_0 | doctor | 176.580 | 178.180 | W509, W510, W511, W512, W513, W514 | And a hat with a brim. |
| U105 | speaker_0 | doctor | 178.180 | 180.300 | W515, W516, W517, W518, W519, W520, W521, W522 | I’m going to prescribe you some artificial tears. |
| U106 | speaker_0 | doctor | 180.300 | 183.420 | W523, W524, W525, W526, W527, W528, W529, W530, W531, W532, W533, W534, W535 | Use them four times a day, even if your eyes don’t feel dry. |
| U107 | speaker_0 | doctor | 183.420 | 184.980 | W536, W537, W538, W539, W540 | It'll help keep them lubricated. |
| U108 | speaker_0 | doctor | 184.980 | 185.840 | W541, W542, W543, W544 | We’ll start with that. |
| U109 | speaker_0 | doctor | 185.840 | 188.960 | W545, W546, W547, W548, W549, W550, W551, W552, W553, W554, W555, W556, W557, W558 | If it doesn’t improve in a couple of weeks, we can discuss other options. |
| U110 | speaker_0 | doctor | 188.960 | 189.220 | W559 | Does |
| U111 | unknown | unknown | 189.320 | 189.320 | W560 | that |
| U112 | speaker_0 | doctor | 189.320 | 190.200 | W561, W562 | sound alright? |
| U113 | speaker_1 | patient | 190.720 | 195.580 | W563, W564, W565, W566, W567, W568, W569 | Sunglasses, hat… eyedrops… Okay, sounds simple enough. |
| U114 | speaker_1 | patient | 195.580 | 195.980 | W570, W571 | I guess. |
| U115 | speaker_1 | patient | 195.980 | 196.800 | W572, W573, W574, W575 | Four times a day… |
| U116 | unknown | unknown | 196.900 | 196.900 | W576 | got |
| U117 | speaker_1 | patient | 196.900 | 197.580 | W577 | it. |
| U118 | speaker_1 | patient | 197.580 | 199.280 | W578, W579, W580 | Artificial tears, huh? |
| U119 | speaker_1 | patient | 199.280 | 200.200 | W581, W582 | What kind? |
| U120 | speaker_1 | patient | 200.200 | 202.160 | W583, W584, W585, W586, W587, W588 | Do I need a special kind? |
| U121 | speaker_1 | patient | 202.160 | 204.800 | W589, W590, W591, W592, W593, W594, W595, W596, W597, W598 | And… how long do I gotta keep using them forever? |
| U122 | speaker_1 | patient | 204.800 | 208.420 | W599, W600, W601, W602, W603, W604, W605, W606, W607, W608, W609, W610, W611 | I just want to get this fixed, not add another thing to remember. |
| U123 | speaker_0 | doctor | 209.280 | 210.960 | W612, W613, W614, W615, W616 | It's a simple artificial tear. |
| U124 | speaker_0 | doctor | 210.960 | 212.560 | W617, W618, W619 | No prescription needed. |
| U125 | speaker_0 | doctor | 212.560 | 217.320 | W620, W621, W622, W623, W624, W625, W626, W627, W628, W629, W630, W631, W632, W633, W634 | I’ll write down a brand name for you, but any preservative -free one will do. |
| U126 | speaker_0 | doctor | 217.320 | 220.140 | W635, W636, W637, W638, W639, W640, W641, W642, W643 | And you’ll need to use them regularly, Mr. pipolo. |
| U127 | speaker_0 | doctor | 220.140 | 222.800 | W644, W645, W646, W647, W648, W649, W650 | It’s not a one -time fix, unfortunately. |
| U128 | speaker_0 | doctor | 222.800 | 224.960 | W651, W652, W653, W654, W655, W656, W657, W658 | The dryness is likely to continue, and these |
| U129 | unknown | unknown | 225.060 | 225.060 | W659 | will |
| U130 | speaker_0 | doctor | 225.060 | 226.740 | W660, W661, W662, W663 | help manage the symptoms. |
| U131 | speaker_0 | doctor | 226.740 | 228.620 | W664, W665, W666, W667, W668, W669, W670, W671 | Think of it like keeping your engine oiled. |
| U132 | speaker_0 | doctor | 228.620 | 231.860 | W672, W673, W674, W675, W676, W677, W678, W679, W680, W681, W682, W683, W684 | You don’t just oil it once and expect it to run smoothly forever. |
| U133 | speaker_0 | doctor | 231.860 | 235.860 | W685, W686, W687, W688, W689, W690, W691, W692, W693, W694, W695, W696, W697 | We can revisit this if it’s not working, but consistent use is key. |
| U134 | speaker_0 | doctor | 235.860 | 238.500 | W698, W699, W700, W701, W702, W703, W704, W705, W706, W707 | Do you have any other questions for me, right now? |

## 10. Complete word-level ASR output

| Word ID | Start (s) | End (s) | ASR output |
|---|---:|---:|---|
| W1 | 0.600 | 0.700 | Good |
| W2 | 0.700 | 1.100 | morning, |
| W3 | 1.100 | 1.320 | Mr. |
| W4 | 1.320 | 1.740 | Pippolo. |
| W5 | 1.740 | 2.280 | Welcome. |
| W6 | 2.280 | 2.560 | I’m |
| W7 | 2.560 | 2.860 | Dr. |
| W8 | 2.860 | 3.060 | Nur |
| W9 | 3.060 | 3.640 | -Rubin. |
| W10 | 3.640 | 4.520 | So, |
| W11 | 4.520 | 4.800 | what |
| W12 | 4.800 | 5.100 | brings |
| W13 | 5.100 | 5.260 | you |
| W14 | 5.260 | 5.420 | in |
| W15 | 5.420 | 5.560 | to |
| W16 | 5.560 | 5.760 | see |
| W17 | 5.760 | 5.880 | me |
| W18 | 5.880 | 6.540 | today? |
| W19 | 7.280 | 7.760 | Morning, |
| W20 | 7.760 | 8.360 | Doctor? |
| W21 | 8.360 | 8.960 | Just… |
| W22 | 8.960 | 9.040 | my |
| W23 | 9.040 | 9.620 | eyes. |
| W24 | 9.620 | 9.700 | They |
| W25 | 9.700 | 9.920 | feel |
| W26 | 9.920 | 10.260 | real |
| W27 | 10.260 | 11.120 | dry. |
| W28 | 11.120 | 11.480 | Been |
| W29 | 11.480 | 11.700 | that |
| W30 | 11.700 | 11.940 | way |
| W31 | 11.940 | 12.100 | a |
| W32 | 12.100 | 12.320 | bit |
| W33 | 12.320 | 12.820 | now. |
| W34 | 12.820 | 13.060 | Not |
| W35 | 13.060 | 13.580 | fun, |
| W36 | 13.580 | 13.680 | you |
| W37 | 13.680 | 14.020 | know. |
| W38 | 14.020 | 14.500 | I |
| W39 | 14.500 | 14.720 | just |
| W40 | 14.720 | 14.940 | want |
| W41 | 14.940 | 15.060 | to |
| W42 | 15.060 | 15.180 | get |
| W43 | 15.180 | 15.420 | this |
| W44 | 15.720 | 15.740 | sorted |
| W45 | 15.740 | 16.000 | if |
| W46 | 16.000 | 16.140 | we |
| W47 | 16.140 | 16.700 | can. |
| W48 | 17.400 | 17.760 | Right. |
| W49 | 17.760 | 18.220 | Dry |
| W50 | 18.220 | 19.020 | eyes. |
| W51 | 19.020 | 19.880 | Okay. |
| W52 | 19.880 | 20.260 | And |
| W53 | 20.260 | 20.500 | how |
| W54 | 20.500 | 20.820 | long |
| W55 | 20.820 | 21.240 | exactly |
| W56 | 21.240 | 21.700 | has |
| W57 | 21.700 | 21.860 | it |
| W58 | 21.860 | 22.080 | been |
| W59 | 22.080 | 22.280 | a |
| W60 | 22.280 | 22.580 | bit |
| W61 | 22.580 | 23.120 | now, |
| W62 | 23.120 | 23.500 | Mr. |
| W63 | 23.500 | 24.160 | Pippolo? |
| W64 | 24.600 | 24.780 | Hm. |
| W65 | 24.780 | 25.720 | A |
| W66 | 25.720 | 25.940 | few |
| W67 | 25.940 | 26.340 | months, |
| W68 | 26.340 | 26.460 | I |
| W69 | 26.460 | 26.900 | guess. |
| W70 | 26.900 | 27.300 | Maybe |
| W71 | 27.300 | 28.220 | longer. |
| W72 | 28.220 | 28.640 | It’s |
| W73 | 28.640 | 28.820 | hard |
| W74 | 28.820 | 28.940 | to |
| W75 | 28.940 | 29.380 | say, |
| W76 | 29.380 | 30.340 | exactly. |
| W77 | 30.340 | 30.620 | Time |
| W78 | 30.620 | 31.040 | kinda |
| W79 | 31.040 | 31.380 | slips |
| W80 | 31.380 | 31.820 | away |
| W81 | 31.820 | 32.140 | when |
| W82 | 32.140 | 32.240 | you |
| W83 | 32.240 | 32.400 | get |
| W84 | 32.400 | 32.540 | to |
| W85 | 32.620 | 32.620 | be |
| W86 | 32.620 | 32.840 | my |
| W87 | 32.840 | 33.380 | age, |
| W88 | 33.380 | 33.540 | you |
| W89 | 33.540 | 33.880 | know? |
| W90 | 33.880 | 34.260 | It |
| W91 | 34.260 | 34.500 | started |
| W92 | 34.500 | 35.260 | slow, |
| W93 | 35.260 | 35.440 | just |
| W94 | 35.440 | 35.620 | a |
| W95 | 35.620 | 35.800 | little |
| W96 | 35.800 | 36.500 | scratchy. |
| W97 | 36.500 | 37.080 | Now, |
| W98 | 37.080 | 37.440 | it's… |
| W99 | 37.440 | 37.680 | well, |
| W100 | 37.680 | 38.340 | dry. |
| W101 | 38.340 | 38.740 | Real |
| W102 | 38.740 | 39.320 | dry, |
| W103 | 39.320 | 39.580 | especially |
| W104 | 39.580 | 40.040 | when |
| W105 | 40.160 | 40.160 | the |
| W106 | 40.160 | 40.420 | wind |
| W107 | 40.420 | 41.100 | blows. |
| W108 | 41.100 | 41.400 | We |
| W109 | 41.400 | 41.560 | get |
| W110 | 41.560 | 41.660 | a |
| W111 | 41.660 | 41.840 | lot |
| W112 | 41.840 | 41.940 | of |
| W113 | 41.940 | 42.160 | wind |
| W114 | 42.160 | 42.700 | here. |
| W115 | 43.240 | 43.620 | Yes, |
| W116 | 43.620 | 43.960 | I |
| W117 | 43.960 | 44.180 | can |
| W118 | 44.180 | 44.900 | imagine. |
| W119 | 44.900 | 45.580 | And |
| W120 | 45.580 | 45.740 | is |
| W121 | 45.740 | 45.880 | it |
| W122 | 45.880 | 46.080 | both |
| W123 | 46.080 | 46.580 | eyes, |
| W124 | 46.580 | 46.780 | or |
| W125 | 46.780 | 47.000 | just |
| W126 | 47.000 | 47.500 | one? |
| W127 | 48.280 | 48.580 | Both |
| W128 | 48.580 | 48.760 | of |
| W129 | 48.760 | 49.100 | them. |
| W130 | 49.100 | 49.440 | Not |
| W131 | 49.440 | 49.640 | much |
| W132 | 49.640 | 50.180 | difference, |
| W133 | 50.180 | 50.500 | really. |
| W134 | 50.500 | 50.840 | Just… |
| W135 | 50.840 | 51.760 | uncomfortable. |
| W136 | 51.760 | 52.420 | Makes |
| W137 | 52.420 | 52.620 | it |
| W138 | 52.620 | 52.760 | hard |
| W139 | 52.760 | 52.980 | to |
| W140 | 52.980 | 53.160 | see |
| W141 | 53.160 | 53.900 | sometimes, |
| W142 | 53.900 | 54.220 | especially |
| W143 | 54.560 | 54.640 | when |
| W144 | 54.640 | 54.800 | I’m |
| W145 | 54.800 | 55.500 | working. |
| W146 | 55.500 | 56.000 | Gotta |
| W147 | 56.000 | 56.240 | keep |
| W148 | 56.240 | 56.480 | them |
| W149 | 56.480 | 56.880 | wet, |
| W150 | 56.880 | 56.980 | you |
| W151 | 56.980 | 57.280 | know? |
| W152 | 57.280 | 57.580 | Before |
| W153 | 57.580 | 57.700 | it |
| W154 | 57.700 | 57.860 | gets |
| W155 | 57.860 | 58.500 | bad. |
| W156 | 59.420 | 59.420 | And |
| W157 | 59.420 | 59.640 | what |
| W158 | 59.640 | 59.880 | sort |
| W159 | 59.880 | 60.000 | of |
| W160 | 60.000 | 60.220 | work |
| W161 | 60.220 | 60.380 | do |
| W162 | 60.380 | 60.500 | you |
| W163 | 60.500 | 60.800 | do, |
| W164 | 60.800 | 61.080 | Mr. |
| W165 | 61.080 | 61.620 | Pippolo? |
| W166 | 62.440 | 62.800 | Cement |
| W167 | 62.800 | 63.440 | work? |
| W168 | 63.440 | 63.820 | Been |
| W169 | 63.820 | 64.180 | doing |
| W170 | 64.180 | 64.360 | it |
| W171 | 64.360 | 64.480 | a |
| W172 | 64.480 | 64.700 | long |
| W173 | 64.700 | 65.540 | time. |
| W174 | 65.540 | 66.100 | Cement |
| W175 | 66.100 | 66.700 | mason, |
| W176 | 66.700 | 67.040 | concrete |
| W177 | 67.040 | 67.840 | finisher. |
| W178 | 67.840 | 68.560 | Outside, |
| W179 | 68.660 | 69.100 | mostly. |
| W180 | 69.100 | 69.380 | Dust |
| W181 | 69.380 | 69.680 | and |
| W182 | 69.680 | 70.500 | stuff. |
| W183 | 70.500 | 70.840 | That |
| W184 | 70.840 | 71.120 | can’t |
| W185 | 71.120 | 71.240 | be |
| W186 | 71.240 | 71.620 | helpin', |
| W187 | 71.620 | 71.720 | I |
| W188 | 71.720 | 72.160 | reckon. |
| W189 | 72.160 | 72.320 | It’s |
| W190 | 72.320 | 72.500 | hard |
| W191 | 72.500 | 72.780 | work, |
| W192 | 72.780 | 73.180 | too. |
| W193 | 73.740 | 74.140 | Right. |
| W194 | 74.140 | 74.640 | Cement |
| W195 | 74.640 | 74.940 | work |
| W196 | 74.940 | 75.920 | outdoors. |
| W197 | 75.920 | 76.640 | Yes, |
| W198 | 76.640 | 77.040 | that |
| W199 | 77.040 | 77.500 | certainly |
| W200 | 77.500 | 77.800 | could |
| W201 | 77.800 | 77.960 | be |
| W202 | 77.960 | 78.760 | contributing. |
| W203 | 78.760 | 79.000 | Have |
| W204 | 79.000 | 79.120 | you |
| W205 | 79.120 | 79.360 | tried |
| W206 | 79.580 | 79.700 | anything |
| W207 | 79.700 | 79.980 | to |
| W208 | 79.980 | 80.220 | help |
| W209 | 80.220 | 80.380 | with |
| W210 | 80.380 | 80.540 | the |
| W211 | 80.540 | 80.880 | dryness |
| W212 | 80.880 | 81.200 | so |
| W213 | 81.200 | 81.800 | far? |
| W214 | 81.800 | 82.560 | Not |
| W215 | 82.560 | 82.860 | much |
| W216 | 82.860 | 83.380 | used. |
| W217 | 83.380 | 83.560 | Some |
| W218 | 83.560 | 84.060 | eyedrops |
| W219 | 84.060 | 84.380 | once |
| W220 | 84.560 | 85.000 | A |
| W221 | 85.000 | 85.280 | long |
| W222 | 85.280 | 85.520 | time |
| W223 | 85.520 | 86.200 | ago. |
| W224 | 86.200 | 86.520 | Didn’t |
| W225 | 86.520 | 86.700 | seem |
| W226 | 86.700 | 86.820 | to |
| W227 | 86.820 | 86.980 | do |
| W228 | 86.980 | 87.420 | much. |
| W229 | 87.420 | 88.000 | Figured |
| W230 | 88.000 | 88.100 | it |
| W231 | 88.100 | 88.240 | would |
| W232 | 88.240 | 88.420 | just |
| W233 | 88.420 | 88.620 | go |
| W234 | 88.620 | 89.200 | away. |
| W235 | 89.200 | 89.480 | It |
| W236 | 89.480 | 90.040 | hasn’t. |
| W237 | 90.260 | 90.460 | Didn’t |
| W238 | 90.460 | 90.580 | want |
| W239 | 90.580 | 90.720 | to |
| W240 | 90.720 | 91.000 | bother |
| W241 | 91.000 | 91.200 | the |
| W242 | 91.200 | 91.520 | doctor |
| W243 | 91.520 | 91.740 | over |
| W244 | 91.740 | 92.320 | nothin. |
| W245 | 92.320 | 92.700 | Thought |
| W246 | 92.700 | 92.860 | it |
| W247 | 92.860 | 92.960 | was |
| W248 | 92.960 | 93.180 | just |
| W249 | 93.180 | 93.440 | old |
| W250 | 93.440 | 93.880 | age, |
| W251 | 93.880 | 93.900 | you |
| W252 | 93.900 | 94.200 | know? |
| W253 | 94.820 | 95.140 | Well, |
| W254 | 95.140 | 95.380 | it’s |
| W255 | 95.380 | 95.580 | good |
| W256 | 95.580 | 95.740 | you |
| W257 | 95.740 | 95.980 | came |
| W258 | 95.980 | 96.180 | in |
| W259 | 96.180 | 96.600 | now. |
| W260 | 96.600 | 96.780 | We |
| W261 | 96.780 | 96.960 | should |
| W262 | 96.960 | 97.140 | have |
| W263 | 97.140 | 97.320 | a |
| W264 | 97.320 | 97.760 | look. |
| W265 | 97.760 | 98.300 | I’m |
| W266 | 98.300 | 98.400 | going |
| W267 | 98.400 | 98.560 | to |
| W268 | 98.560 | 98.720 | do |
| W269 | 98.720 | 98.860 | a |
| W270 | 98.860 | 99.080 | quick |
| W271 | 99.080 | 99.440 | exam |
| W272 | 99.620 | 99.640 | of |
| W273 | 99.640 | 99.780 | your |
| W274 | 99.780 | 100.300 | eyes, |
| W275 | 100.300 | 100.580 | just |
| W276 | 100.580 | 100.780 | to |
| W277 | 100.780 | 100.980 | see |
| W278 | 100.980 | 101.240 | what’s |
| W279 | 101.240 | 101.400 | going |
| W280 | 101.400 | 102.300 | on. |
| W281 | 102.300 | 102.700 | It |
| W282 | 102.700 | 103.000 | won’t |
| W283 | 103.000 | 103.180 | take |
| W284 | 103.180 | 103.760 | long. |
| W285 | 103.760 | 103.980 | Can |
| W286 | 103.980 | 104.100 | you |
| W287 | 104.100 | 104.340 | sit |
| W288 | 104.340 | 104.500 | up |
| W289 | 104.500 | 104.800 | straight |
| W290 | 104.980 | 105.020 | for |
| W291 | 105.020 | 105.440 | me? |
| W292 | 105.440 | 106.380 | Sure, |
| W293 | 106.380 | 106.760 | straight |
| W294 | 106.760 | 107.220 | up. |
| W295 | 107.220 | 107.540 | Not |
| W296 | 107.540 | 107.740 | as |
| W297 | 107.740 | 107.980 | easy |
| W298 | 107.980 | 108.100 | as |
| W299 | 108.100 | 108.260 | it |
| W300 | 108.260 | 108.380 | used |
| W301 | 108.380 | 108.540 | to |
| W302 | 108.540 | 108.820 | be, |
| W303 | 108.820 | 109.040 | but |
| W304 | 109.040 | 109.140 | I |
| W305 | 109.140 | 109.280 | can |
| W306 | 109.280 | 109.860 | manage. |
| W307 | 109.860 | 110.200 | Just |
| W308 | 110.200 | 110.440 | tell |
| W309 | 110.540 | 110.540 | me |
| W310 | 110.540 | 110.720 | what |
| W311 | 110.720 | 110.880 | you |
| W312 | 110.880 | 111.060 | need |
| W313 | 111.060 | 111.200 | me |
| W314 | 111.200 | 111.340 | to |
| W315 | 111.340 | 111.940 | do. |
| W316 | 111.940 | 112.240 | Hurry |
| W317 | 112.240 | 112.420 | it |
| W318 | 112.420 | 112.680 | up, |
| W319 | 112.680 | 112.880 | though, |
| W320 | 112.880 | 113.080 | would |
| W321 | 113.080 | 113.320 | ya? |
| W322 | 113.320 | 114.000 | I |
| W323 | 114.000 | 114.160 | got |
| W324 | 114.160 | 114.380 | things |
| W325 | 114.380 | 114.620 | to |
| W326 | 114.620 | 115.240 | do. |
| W327 | 116.080 | 116.640 | Alright. |
| W328 | 116.640 | 117.000 | Just |
| W329 | 117.000 | 117.540 | look… |
| W330 | 117.540 | 117.700 | straight |
| W331 | 117.700 | 118.580 | ahead. |
| W332 | 118.580 | 118.920 | I’m |
| W333 | 118.920 | 119.020 | just |
| W334 | 119.020 | 119.220 | going |
| W335 | 119.220 | 119.380 | to |
| W336 | 119.380 | 119.620 | check |
| W337 | 119.620 | 119.780 | the |
| W338 | 119.780 | 119.940 | back |
| W339 | 119.940 | 120.100 | of |
| W340 | 120.100 | 120.260 | your |
| W341 | 120.260 | 120.700 | eye. |
| W342 | 120.700 | 121.060 | Tell |
| W343 | 121.060 | 121.200 | me |
| W344 | 121.200 | 121.340 | if |
| W345 | 121.340 | 121.460 | the |
| W346 | 121.460 | 121.700 | light |
| W347 | 121.840 | 121.840 | is |
| W348 | 121.840 | 122.020 | too |
| W349 | 122.020 | 122.640 | bright. |
| W350 | 122.640 | 123.440 | Hmm… |
| W351 | 123.440 | 124.260 | Okay. |
| W352 | 124.260 | 124.700 | And |
| W353 | 124.700 | 124.980 | now, |
| W354 | 124.980 | 125.040 | the |
| W355 | 125.040 | 125.260 | left |
| W356 | 125.260 | 125.840 | eye. |
| W357 | 125.840 | 126.680 | Okay, |
| W358 | 126.680 | 126.820 | your |
| W359 | 126.820 | 127.300 | corneas |
| W360 | 127.300 | 127.460 | are |
| W361 | 127.460 | 127.560 | a |
| W362 | 127.560 | 127.720 | bit |
| W363 | 127.720 | 128.220 | dry, |
| W364 | 128.220 | 128.620 | as |
| W365 | 128.620 | 129.400 | expected. |
| W366 | 129.400 | 129.820 | There’s |
| W367 | 129.820 | 129.940 | some |
| W368 | 130.060 | 130.200 | mild |
| W369 | 130.200 | 130.920 | conjunctival |
| W370 | 130.920 | 131.640 | injection, |
| W371 | 131.640 | 131.780 | but |
| W372 | 131.780 | 132.020 | nothing |
| W373 | 132.020 | 132.960 | alarming. |
| W374 | 132.960 | 133.280 | I’m |
| W375 | 133.280 | 133.460 | also |
| W376 | 133.460 | 133.800 | seeing |
| W377 | 133.800 | 133.960 | a |
| W378 | 133.960 | 134.080 | bit |
| W379 | 134.080 | 134.220 | of |
| W380 | 134.220 | 134.900 | pengecula |
| W381 | 134.900 | 135.100 | on |
| W382 | 135.100 | 135.320 | both |
| W383 | 135.320 | 136.020 | eyes. |
| W384 | 136.020 | 136.320 | Those |
| W385 | 136.320 | 136.500 | are |
| W386 | 136.600 | 136.840 | those… |
| W387 | 136.840 | 137.280 | yellowish |
| W388 | 137.280 | 137.940 | bumps? |
| W389 | 137.940 | 138.320 | Pretty |
| W390 | 138.320 | 138.720 | common |
| W391 | 138.720 | 138.960 | with |
| W392 | 138.960 | 139.160 | sun |
| W393 | 139.160 | 140.020 | exposure. |
| W394 | 140.020 | 140.240 | They |
| W395 | 140.240 | 140.540 | aren’t |
| W396 | 140.540 | 140.840 | causing |
| W397 | 140.840 | 141.120 | any |
| W398 | 141.120 | 141.500 | immediate |
| W399 | 141.760 | 142.260 | problems, |
| W400 | 142.260 | 142.380 | but |
| W401 | 142.380 | 142.540 | we |
| W402 | 142.540 | 142.720 | need |
| W403 | 142.720 | 142.820 | to |
| W404 | 142.820 | 143.060 | protect |
| W405 | 143.060 | 143.320 | your |
| W406 | 143.320 | 143.900 | eyes. |
| W407 | 143.900 | 144.680 | Yellow… |
| W408 | 144.680 | 145.620 | bumps? |
| W409 | 145.620 | 145.960 | Never |
| W410 | 145.960 | 146.260 | heard |
| W411 | 146.260 | 146.400 | of |
| W412 | 146.400 | 147.200 | them. |
| W413 | 147.200 | 147.520 | Sun |
| W414 | 147.680 | 148.280 | exposure, |
| W415 | 148.280 | 148.660 | huh? |
| W416 | 148.660 | 149.040 | Been |
| W417 | 149.040 | 149.440 | working |
| W418 | 149.440 | 149.660 | in |
| W419 | 149.660 | 149.720 | the |
| W420 | 149.720 | 150.000 | sun |
| W421 | 150.000 | 150.460 | for… |
| W422 | 150.460 | 150.900 | well, |
| W423 | 150.900 | 151.040 | a |
| W424 | 151.040 | 151.280 | long |
| W425 | 151.280 | 151.780 | time. |
| W426 | 151.780 | 152.080 | So, |
| W427 | 152.080 | 152.300 | what |
| W428 | 152.300 | 152.420 | does |
| W429 | 152.420 | 152.620 | that |
| W430 | 152.620 | 153.060 | mean? |
| W431 | 153.540 | 153.560 | What |
| W432 | 153.560 | 153.680 | do |
| W433 | 153.680 | 153.800 | I |
| W434 | 153.800 | 154.000 | gotta |
| W435 | 154.000 | 154.200 | do |
| W436 | 154.200 | 154.460 | about |
| W437 | 154.460 | 154.860 | it? |
| W438 | 154.860 | 155.120 | Just |
| W439 | 155.120 | 155.400 | tell |
| W440 | 155.400 | 155.560 | me |
| W441 | 155.560 | 156.000 | straight, |
| W442 | 156.000 | 156.460 | Doctor. |
| W443 | 156.460 | 156.880 | I |
| W444 | 156.880 | 157.100 | don’t |
| W445 | 157.100 | 157.280 | need |
| W446 | 157.280 | 157.420 | a |
| W447 | 157.420 | 157.560 | lot |
| W448 | 157.560 | 157.700 | of |
| W449 | 157.800 | 157.880 | fancy |
| W450 | 157.880 | 158.860 | words. |
| W451 | 158.860 | 159.480 | It |
| W452 | 159.480 | 159.680 | means |
| W453 | 159.680 | 159.900 | the |
| W454 | 159.900 | 160.220 | sun |
| W455 | 160.220 | 160.460 | has |
| W456 | 160.460 | 160.880 | damaged |
| W457 | 160.880 | 161.100 | the |
| W458 | 161.100 | 161.380 | surface |
| W459 | 161.380 | 161.580 | of |
| W460 | 161.580 | 161.700 | your |
| W461 | 161.700 | 162.220 | eyes, |
| W462 | 162.220 | 162.700 | causing |
| W463 | 162.700 | 163.280 | dryness |
| W464 | 163.560 | 163.580 | and |
| W465 | 163.580 | 163.760 | those |
| W466 | 163.760 | 164.000 | little |
| W467 | 164.000 | 165.000 | bumps. |
| W468 | 165.000 | 165.460 | It’s |
| W469 | 165.460 | 165.620 | not |
| W470 | 165.620 | 165.960 | serious |
| W471 | 165.960 | 166.300 | right |
| W472 | 166.300 | 166.820 | now, |
| W473 | 166.820 | 167.100 | but |
| W474 | 167.100 | 167.220 | it |
| W475 | 167.220 | 167.340 | can |
| W476 | 167.340 | 167.460 | get |
| W477 | 167.460 | 167.700 | more |
| W478 | 167.700 | 168.140 | uncomfortable |
| W479 | 168.460 | 168.460 | and |
| W480 | 168.460 | 168.660 | even |
| W481 | 168.660 | 168.920 | affect |
| W482 | 168.920 | 169.140 | your |
| W483 | 169.140 | 169.400 | vision |
| W484 | 169.400 | 169.560 | if |
| W485 | 169.560 | 169.640 | we |
| W486 | 169.640 | 169.840 | don’t |
| W487 | 169.840 | 170.120 | manage |
| W488 | 170.120 | 170.760 | it. |
| W489 | 170.760 | 171.220 | First, |
| W490 | 171.220 | 171.300 | and |
| W491 | 171.300 | 171.520 | most |
| W492 | 171.520 | 172.140 | importantly, |
| W493 | 172.140 | 172.220 | you |
| W494 | 172.220 | 172.380 | need |
| W495 | 172.480 | 172.480 | to |
| W496 | 172.480 | 172.720 | protect |
| W497 | 172.720 | 173.000 | your |
| W498 | 173.000 | 173.220 | eyes |
| W499 | 173.220 | 173.400 | from |
| W500 | 173.400 | 173.540 | the |
| W501 | 173.540 | 174.220 | sun. |
| W502 | 174.220 | 174.360 | That |
| W503 | 174.360 | 174.600 | means |
| W504 | 174.600 | 175.040 | sunglasses |
| W505 | 175.040 | 175.500 | even |
| W506 | 175.500 | 175.720 | on |
| W507 | 175.720 | 176.000 | cloudy |
| W508 | 176.000 | 176.580 | days. |
| W509 | 176.580 | 176.900 | And |
| W510 | 176.900 | 177.000 | a |
| W511 | 177.000 | 177.200 | hat |
| W512 | 177.300 | 177.360 | with |
| W513 | 177.360 | 177.480 | a |
| W514 | 177.480 | 178.180 | brim. |
| W515 | 178.180 | 178.440 | I’m |
| W516 | 178.440 | 178.520 | going |
| W517 | 178.520 | 178.660 | to |
| W518 | 178.660 | 178.940 | prescribe |
| W519 | 178.940 | 179.200 | you |
| W520 | 179.200 | 179.340 | some |
| W521 | 179.340 | 179.620 | artificial |
| W522 | 179.620 | 180.300 | tears. |
| W523 | 180.300 | 180.420 | Use |
| W524 | 180.420 | 180.640 | them |
| W525 | 180.640 | 180.820 | four |
| W526 | 180.820 | 181.080 | times |
| W527 | 181.220 | 181.260 | a |
| W528 | 181.260 | 181.620 | day, |
| W529 | 181.620 | 182.020 | even |
| W530 | 182.020 | 182.160 | if |
| W531 | 182.160 | 182.260 | your |
| W532 | 182.260 | 182.460 | eyes |
| W533 | 182.460 | 182.720 | don’t |
| W534 | 182.720 | 182.880 | feel |
| W535 | 182.880 | 183.420 | dry. |
| W536 | 183.420 | 183.520 | It'll |
| W537 | 183.520 | 183.700 | help |
| W538 | 183.700 | 183.860 | keep |
| W539 | 183.860 | 184.080 | them |
| W540 | 184.080 | 184.980 | lubricated. |
| W541 | 184.980 | 185.120 | We’ll |
| W542 | 185.120 | 185.320 | start |
| W543 | 185.400 | 185.460 | with |
| W544 | 185.460 | 185.840 | that. |
| W545 | 185.840 | 185.960 | If |
| W546 | 185.960 | 186.060 | it |
| W547 | 186.060 | 186.300 | doesn’t |
| W548 | 186.300 | 186.560 | improve |
| W549 | 186.560 | 186.780 | in |
| W550 | 186.780 | 186.840 | a |
| W551 | 186.840 | 187.040 | couple |
| W552 | 187.040 | 187.140 | of |
| W553 | 187.140 | 187.520 | weeks, |
| W554 | 187.520 | 187.620 | we |
| W555 | 187.620 | 187.760 | can |
| W556 | 187.760 | 188.000 | discuss |
| W557 | 188.000 | 188.280 | other |
| W558 | 188.280 | 188.960 | options. |
| W559 | 188.960 | 189.220 | Does |
| W560 | 189.320 | 189.320 | that |
| W561 | 189.320 | 189.580 | sound |
| W562 | 189.580 | 190.200 | alright? |
| W563 | 190.720 | 191.540 | Sunglasses, |
| W564 | 191.540 | 192.180 | hat… |
| W565 | 192.180 | 193.760 | eyedrops… |
| W566 | 193.760 | 194.520 | Okay, |
| W567 | 194.520 | 194.800 | sounds |
| W568 | 194.800 | 195.180 | simple |
| W569 | 195.180 | 195.580 | enough. |
| W570 | 195.580 | 195.660 | I |
| W571 | 195.660 | 195.980 | guess. |
| W572 | 195.980 | 196.060 | Four |
| W573 | 196.060 | 196.340 | times |
| W574 | 196.340 | 196.540 | a |
| W575 | 196.540 | 196.800 | day… |
| W576 | 196.900 | 196.900 | got |
| W577 | 196.900 | 197.580 | it. |
| W578 | 197.580 | 198.300 | Artificial |
| W579 | 198.300 | 198.920 | tears, |
| W580 | 198.920 | 199.280 | huh? |
| W581 | 199.280 | 199.600 | What |
| W582 | 199.600 | 200.200 | kind? |
| W583 | 200.200 | 200.760 | Do |
| W584 | 200.760 | 200.900 | I |
| W585 | 200.900 | 201.100 | need |
| W586 | 201.100 | 201.220 | a |
| W587 | 201.220 | 201.440 | special |
| W588 | 201.440 | 202.160 | kind? |
| W589 | 202.160 | 202.480 | And… |
| W590 | 202.480 | 202.700 | how |
| W591 | 202.700 | 203.000 | long |
| W592 | 203.000 | 203.120 | do |
| W593 | 203.120 | 203.220 | I |
| W594 | 203.360 | 203.380 | gotta |
| W595 | 203.380 | 203.580 | keep |
| W596 | 203.580 | 203.960 | using |
| W597 | 203.960 | 204.160 | them |
| W598 | 204.160 | 204.800 | forever? |
| W599 | 204.800 | 205.120 | I |
| W600 | 205.120 | 205.320 | just |
| W601 | 205.320 | 205.520 | want |
| W602 | 205.520 | 205.660 | to |
| W603 | 205.660 | 205.760 | get |
| W604 | 205.760 | 206.040 | this |
| W605 | 206.040 | 206.560 | fixed, |
| W606 | 206.560 | 206.700 | not |
| W607 | 206.700 | 206.940 | add |
| W608 | 206.940 | 207.260 | another |
| W609 | 207.260 | 207.560 | thing |
| W610 | 207.560 | 207.740 | to |
| W611 | 207.900 | 208.420 | remember. |
| W612 | 209.280 | 209.440 | It's |
| W613 | 209.440 | 209.480 | a |
| W614 | 209.480 | 209.840 | simple |
| W615 | 209.840 | 210.160 | artificial |
| W616 | 210.160 | 210.960 | tear. |
| W617 | 210.960 | 211.220 | No |
| W618 | 211.220 | 211.620 | prescription |
| W619 | 211.620 | 212.560 | needed. |
| W620 | 212.560 | 213.520 | I’ll |
| W621 | 213.520 | 213.720 | write |
| W622 | 213.720 | 213.920 | down |
| W623 | 213.920 | 214.100 | a |
| W624 | 214.100 | 214.280 | brand |
| W625 | 214.280 | 214.540 | name |
| W626 | 214.540 | 214.820 | for |
| W627 | 214.980 | 215.160 | you, |
| W628 | 215.160 | 215.320 | but |
| W629 | 215.320 | 215.560 | any |
| W630 | 215.560 | 216.180 | preservative |
| W631 | 216.180 | 216.440 | -free |
| W632 | 216.440 | 216.700 | one |
| W633 | 216.700 | 216.860 | will |
| W634 | 216.860 | 217.320 | do. |
| W635 | 217.320 | 217.820 | And |
| W636 | 217.820 | 218.020 | you’ll |
| W637 | 218.020 | 218.180 | need |
| W638 | 218.180 | 218.360 | to |
| W639 | 218.360 | 218.520 | use |
| W640 | 218.520 | 218.700 | them |
| W641 | 218.700 | 219.300 | regularly, |
| W642 | 219.300 | 219.540 | Mr. |
| W643 | 219.680 | 220.140 | pipolo. |
| W644 | 220.140 | 220.880 | It’s |
| W645 | 220.880 | 221.020 | not |
| W646 | 221.020 | 221.100 | a |
| W647 | 221.100 | 221.280 | one |
| W648 | 221.280 | 221.460 | -time |
| W649 | 221.460 | 221.900 | fix, |
| W650 | 221.900 | 222.800 | unfortunately. |
| W651 | 222.800 | 223.040 | The |
| W652 | 223.040 | 223.420 | dryness |
| W653 | 223.420 | 223.580 | is |
| W654 | 223.580 | 223.820 | likely |
| W655 | 223.820 | 224.080 | to |
| W656 | 224.080 | 224.700 | continue, |
| W657 | 224.700 | 224.800 | and |
| W658 | 224.800 | 224.960 | these |
| W659 | 225.060 | 225.060 | will |
| W660 | 225.060 | 225.280 | help |
| W661 | 225.280 | 225.660 | manage |
| W662 | 225.660 | 225.760 | the |
| W663 | 225.760 | 226.740 | symptoms. |
| W664 | 226.740 | 227.020 | Think |
| W665 | 227.020 | 227.160 | of |
| W666 | 227.160 | 227.200 | it |
| W667 | 227.200 | 227.360 | like |
| W668 | 227.360 | 227.660 | keeping |
| W669 | 227.660 | 227.860 | your |
| W670 | 227.860 | 228.100 | engine |
| W671 | 228.100 | 228.620 | oiled. |
| W672 | 228.620 | 228.760 | You |
| W673 | 228.760 | 228.960 | don’t |
| W674 | 228.960 | 229.140 | just |
| W675 | 229.140 | 229.380 | oil |
| W676 | 229.380 | 229.540 | it |
| W677 | 229.640 | 229.760 | once |
| W678 | 229.760 | 229.920 | and |
| W679 | 229.920 | 230.220 | expect |
| W680 | 230.220 | 230.440 | it |
| W681 | 230.440 | 230.580 | to |
| W682 | 230.580 | 230.720 | run |
| W683 | 230.720 | 231.040 | smoothly |
| W684 | 231.040 | 231.860 | forever. |
| W685 | 231.860 | 232.300 | We |
| W686 | 232.300 | 232.440 | can |
| W687 | 232.440 | 232.760 | revisit |
| W688 | 232.760 | 233.080 | this |
| W689 | 233.080 | 233.260 | if |
| W690 | 233.260 | 233.400 | it’s |
| W691 | 233.400 | 233.560 | not |
| W692 | 233.560 | 234.000 | working, |
| W693 | 234.000 | 234.200 | but |
| W694 | 234.340 | 234.580 | consistent |
| W695 | 234.580 | 234.940 | use |
| W696 | 234.940 | 235.180 | is |
| W697 | 235.180 | 235.860 | key. |
| W698 | 235.860 | 236.180 | Do |
| W699 | 236.180 | 236.280 | you |
| W700 | 236.280 | 236.420 | have |
| W701 | 236.420 | 236.580 | any |
| W702 | 236.580 | 236.780 | other |
| W703 | 236.780 | 237.140 | questions |
| W704 | 237.140 | 237.420 | for |
| W705 | 237.420 | 237.740 | me, |
| W706 | 237.740 | 238.060 | right |
| W707 | 238.060 | 238.500 | now? |

## 11. Acoustic diarization intervals

| Interval | Start (s) | End (s) | Acoustic label |
|---|---:|---:|---|
| 1 | 0.031 | 5.026 | speaker_0 |
| 2 | 5.026 | 6.562 | speaker_1 |
| 3 | 6.562 | 6.916 | speaker_0 |
| 4 | 6.916 | 17.024 | speaker_1 |
| 5 | 17.024 | 24.162 | speaker_0 |
| 6 | 24.162 | 24.196 | speaker_1 |
| 7 | 24.550 | 24.837 | speaker_1 |
| 8 | 25.698 | 43.737 | speaker_1 |
| 9 | 43.737 | 43.923 | speaker_0 |
| 10 | 43.923 | 43.957 | speaker_1 |
| 11 | 43.957 | 47.534 | speaker_0 |
| 12 | 48.462 | 58.604 | speaker_1 |
| 13 | 59.363 | 60.967 | speaker_1 |
| 14 | 64.223 | 73.724 | speaker_1 |
| 15 | 73.724 | 81.841 | speaker_0 |
| 16 | 82.482 | 94.936 | speaker_1 |
| 17 | 94.936 | 102.023 | speaker_0 |
| 18 | 102.074 | 102.175 | speaker_0 |
| 19 | 102.580 | 105.466 | speaker_0 |
| 20 | 105.989 | 106.006 | speaker_0 |
| 21 | 106.006 | 115.642 | speaker_1 |
| 22 | 115.996 | 116.063 | speaker_1 |
| 23 | 116.063 | 122.577 | speaker_0 |
| 24 | 123.117 | 123.522 | speaker_1 |
| 25 | 123.522 | 123.539 | speaker_0 |
| 26 | 123.742 | 145.763 | speaker_0 |
| 27 | 145.763 | 159.027 | speaker_1 |
| 28 | 159.331 | 159.348 | speaker_1 |
| 29 | 159.348 | 191.039 | speaker_0 |
| 30 | 191.039 | 208.285 | speaker_1 |
| 31 | 209.264 | 212.470 | speaker_0 |
| 32 | 213.382 | 238.508 | speaker_0 |

## 12. Speech-detection intervals

| Interval | Start (s) | End (s) |
|---|---:|---:|
| 1 | 0.600 | 3.800 |
| 2 | 4.100 | 6.600 |
| 3 | 7.400 | 8.500 |
| 4 | 8.700 | 11.200 |
| 5 | 11.400 | 14.100 |
| 6 | 14.400 | 16.800 |
| 7 | 17.300 | 19.200 |
| 8 | 19.400 | 24.300 |
| 9 | 25.800 | 27.000 |
| 10 | 27.100 | 28.200 |
| 11 | 28.400 | 30.300 |
| 12 | 30.500 | 34.100 |
| 13 | 34.200 | 36.700 |
| 14 | 36.800 | 38.400 |
| 15 | 38.600 | 41.200 |
| 16 | 41.300 | 42.800 |
| 17 | 43.200 | 45.200 |
| 18 | 45.500 | 47.700 |
| 19 | 48.400 | 49.200 |
| 20 | 49.300 | 51.900 |
| 21 | 52.300 | 55.400 |
| 22 | 55.900 | 58.600 |
| 23 | 59.300 | 63.700 |
| 24 | 63.800 | 65.400 |
| 25 | 65.700 | 70.200 |
| 26 | 70.700 | 73.300 |
| 27 | 73.700 | 76.100 |
| 28 | 76.200 | 78.800 |
| 29 | 78.900 | 82.000 |
| 30 | 82.500 | 84.800 |
| 31 | 85.000 | 86.200 |
| 32 | 86.300 | 87.600 |
| 33 | 87.700 | 89.300 |
| 34 | 89.400 | 90.100 |
| 35 | 90.200 | 92.400 |
| 36 | 92.600 | 94.300 |
| 37 | 94.700 | 102.100 |
| 38 | 102.600 | 105.600 |
| 39 | 106.000 | 107.400 |
| 40 | 107.500 | 108.500 |
| 41 | 108.600 | 110.000 |
| 42 | 110.100 | 111.800 |
| 43 | 112.100 | 113.600 |
| 44 | 113.900 | 115.100 |
| 45 | 116.000 | 116.600 |
| 46 | 116.900 | 118.400 |
| 47 | 118.700 | 120.800 |
| 48 | 120.900 | 122.700 |
| 49 | 123.100 | 123.600 |
| 50 | 123.700 | 124.500 |
| 51 | 124.600 | 126.000 |
| 52 | 126.300 | 129.500 |
| 53 | 129.600 | 132.800 |
| 54 | 133.100 | 138.100 |
| 55 | 138.200 | 140.100 |
| 56 | 140.200 | 144.000 |
| 57 | 144.300 | 145.300 |
| 58 | 145.800 | 146.700 |
| 59 | 147.300 | 148.800 |
| 60 | 149.000 | 153.200 |
| 61 | 153.400 | 156.600 |
| 62 | 156.800 | 158.900 |
| 63 | 159.300 | 162.400 |
| 64 | 162.500 | 164.700 |
| 65 | 165.200 | 170.600 |
| 66 | 170.800 | 174.100 |
| 67 | 174.300 | 176.700 |
| 68 | 176.800 | 178.100 |
| 69 | 178.300 | 181.800 |
| 70 | 181.900 | 190.300 |
| 71 | 190.700 | 193.400 |
| 72 | 194.100 | 197.300 |
| 73 | 197.900 | 200.300 |
| 74 | 200.700 | 205.000 |
| 75 | 205.100 | 208.300 |
| 76 | 209.200 | 212.500 |
| 77 | 213.400 | 217.500 |
| 78 | 217.700 | 220.400 |
| 79 | 220.600 | 222.900 |
| 80 | 223.000 | 226.700 |
| 81 | 226.900 | 232.000 |
| 82 | 232.200 | 235.800 |
| 83 | 236.100 | 238.700 |

## Interpretation

This is a working, source-linked audio-to-SOAP example with model-based review. It is not proof that every generated fact is clinically correct. The ASR has measured lexical errors; the rule extractor missed this case; 13 utterance groups retain unknown roles; the verifier has known false-support behavior in other controls; and the remaining numeric alert is a formatting false alarm. All of these limits are retained rather than hidden.
