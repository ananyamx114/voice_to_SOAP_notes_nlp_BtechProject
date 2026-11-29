# Journal Submission Strategy and Paper Readiness Checklist

**Analysis date:** 29 November 2026

This document provides a focused plan for preparing the Voice-to-SOAP research paper for journal submission. It intentionally excludes a general project audit and concentrates on:

- What the paper must add or clarify.
- What experiments and evidence are required.
- Which reporting statements and disclosures are needed.
- Which journal is the strongest first target.
- What must be completed before submission.
- Which manuscript changes are required for each stage of revision.

All indexing, fees, templates, word limits, review timelines and submission rules must be rechecked on the journal's official website immediately before submission.

## Table of contents

- [Recommended submission order](#recommended-submission-order)
- [What the paper must demonstrate](#what-the-paper-must-demonstrate)
- [Essential pre-submission work](#essential-pre-submission-work)
- [High-impact improvements](#high-impact-improvements)
- [Paper-writing plan](#paper-writing-plan)
- [Required manuscript statements](#required-manuscript-statements)
- [Reporting and reproducibility package](#reporting-and-reproducibility-package)
- [Journal shortlist](#journal-shortlist)
- [BMC Medical Informatics and Decision Making](#bmc-medical-informatics-and-decision-making)
- [JMIR Medical Informatics](#jmir-medical-informatics)
- [PLOS Digital Health](#plos-digital-health)
- [Other credible international options](#other-credible-international-options)
- [Indian options](#indian-options)
- [Journal comparison](#journal-comparison)
- [Submission requirements checklist](#submission-requirements-checklist)
- [Priority action plan](#priority-action-plan)
- [Submission sequence](#submission-sequence)
- [Sources](#sources)

## Recommended submission order

1. **First choice: BMC Medical Informatics and Decision Making**
2. **Alternative: JMIR Medical Informatics**
3. **Alternative: PLOS Digital Health**
4. **Broader applied-health option: DIGITAL HEALTH or Health Informatics Journal**
5. **Ambitious after stronger validation: Journal of Biomedical Informatics, International Journal of Medical Informatics or npj Digital Medicine**
6. **Indian fallback: CSI Transactions on ICT**, only if a specialist clinical-informatics route is not suitable

Do not submit the paper to multiple journals at the same time.

## What the paper must demonstrate

The paper should answer one clear research question with a controlled experimental comparison. It should not claim that the system is clinically validated or ready for unsupervised clinical use.

### Core scientific contribution

A credible paper will need to show:

- A clearly defined task and final population.
- A fixed, documented dataset and held-out test split.
- Separate transcription, fact extraction and SOAP-generation evaluations.
- Matched baselines and ablations.
- Multiple seeds or repeated runs where feasible.
- Statistical uncertainty for primary outcomes.
- Independent expert review of clinical factuality.
- A report of formatting, truncation and invalid-output failures.
- A clear explanation of clinical, dataset and platform limitations.
- Evidence that all generated notes remain subject to clinician approval.

### Primary outcomes

The primary reported outcome should not be ROUGE-L alone. Add or prioritize:

1. **Valid structured output rate**
2. **Clinician-rated factual completeness**
3. **Clinician-rated factual correctness**
4. **Unsupported-claim rate**
5. **Omission rate**
6. **Source-citation correctness**
7. **Assertion and negation accuracy**
8. **SOAP-section assignment accuracy**
9. **Clinician editing burden**
10. **Human approval status**

Reference-overlap scores such as ROUGE-L can remain as secondary process measures.

## Essential pre-submission work

The following work should be completed before submission to an established clinical-informatics journal.

### 1. Build a representative clinician-labelled test set

Create a gold dataset that includes:

- Symptoms and findings.
- Present, absent, uncertain and historical assertions.
- Medications, doses, units and routes.
- Procedures and test results.
- Diagnoses and assessments.
- Treatment and follow-up plans.
- Source utterance or transcript span for every labelled fact.
- Expected SOAP section for each claim.
- Unsupported or missing statements.

Use at least two independent reviewers. Report:

- Total labelled encounters.
- Number and experience of reviewers.
- Randomization or selection method.
- Inter-rater agreement, such as Cohen's kappa or Krippendorff's alpha.
- Adjudication process.
- Inclusion and exclusion criteria.
- Disagreement and ambiguity rates.

Do not select only easy examples for the final human-reviewed set.

### 2. Validate clinical factuality

For each generated SOAP note, have reviewers record:

- Correct claims.
- Unsupported claims.
- Contradictory claims.
- Missing major information.
- Incorrect negation.
- Incorrect dosage or unit.
- Incorrect temporal assignment.
- Incorrect speaker or role.
- Correct evidence source.
- Unsafe or potentially harmful content.

Add a checklist or error taxonomy. Report per-note and per-section rates rather than one subjective overall score.

### 3. Complete an independent end-to-end benchmark

If the paper discusses audio-to-SOAP, use independent recordings that are not included in ASR training or text-generation training.

The benchmark should report:

- ASR WER/CER for the exact audio cohort.
- Speaker-diarization and doctor/patient-role results, if included.
- Extraction precision and recall.
- Structured JSON validity.
- Clinical factuality.
- Citation correctness.
- Clinician editing and approval status.
- Results by language and recording type.
- Propagation of ASR errors into final SOAP notes.

Two SOAP test encounters shared with ASR training must be excluded from any independent end-to-end claim.

### 4. Fix and test the output-formatting problem

Before reporting structured generation:

- Compare larger output budgets with constrained JSON decoding or grammar-constrained generation.
- Treat JSON validity and format errors as primary outcomes.
- Tune only on training and validation data.
- Keep the test set fixed until all settings are selected.
- Add post-generation validation and error reporting.
- Report unfinished strings, repeated text, truncation and schema violations separately.
- Do not repair or silently discard invalid test outputs in the headline metric.

### 5. Add matched baselines and ablations

At minimum:

- Pretrained model.
- LoRA fine-tuned model.
- Transcript-only generation.
- Transcript plus extracted-fact generation.
- Evidence-cited claim model, if still a separate research track.
- Strong prompt baseline.
- Output-budget or structured-decoding baseline.
- Human-reviewed reference note, where available.

Do not combine heuristic ACI-Bench, BeTraC-2000 and evidence-cited schema results into a single model comparison.

### 6. Quantify uncertainty and robustness

Use:

- Multiple random seeds where training is feasible.
- Bootstrap confidence intervals at the encounter level.
- Paired comparisons on exactly matched cases.
- Confidence intervals for validity, clinical-error, and ROUGE-L differences.
- Sensitivity analyses for output length and invalid outputs.
- Separate valid-only and all-case metrics.

State that encounter-level bootstrap intervals do not capture variation across training seeds or datasets.

### 7. Strengthen the ASR evidence

The ASR section needs:

- One frozen training set and frozen held-out test set.
- Separate English, Hindi, Marathi and code-mixed evaluation.
- An independent clinical-audio test.
- Native-speaker or qualified-linguist review of reference transcripts.
- Numeric and negation mismatch audits.
- Matched decoding settings.
- Exact model revisions and hardware.
- A disclosure that FLEURS is general read speech, not clinical dialogue.
- Reproducible normalization and scoring scripts.

Do not pool unlike dataset/language groups into a single headline WER.

### 8. Complete ethics and governance documentation

Prepare:

- Institutional ethics approval or a written exemption.
- Consent status for any real recordings.
- Dataset licence and usage restrictions.
- Privacy and data retention procedure.
- De-identification process and verification.
- Clinician authorization workflow.
- Incident, escalation and rollback procedures.
- AI use disclosure.
- Conflict-of-interest and funding declarations.
- Data and code availability statement.

Generated notes must remain pending clinician approval until a human review workflow records explicit approval.

## High-impact improvements

### Data quality

- Remove overlap and duplicates across training, validation and test sets.
- Check patient-, encounter-, dialogue-, audio-hash and normalized-text overlap.
- Create a demographic and language-coverage report.
- Record recording quality and background noise.
- Verify that the target notes are accurate enough to serve as references.

### Extraction quality

- Label a representative extraction set.
- Report precision, recall and F1 by category.
- Report negation-scope and assertion accuracy.
- Report source-span coverage.
- Improve medication, dosage and section-assignment rules before claiming an evidence-cited benefit.

### Generation quality

- Separate factuality from overlap.
- Measure omission and unsupported information.
- Test direct, extracted-fact and citation-grounded generation methods separately.
- Test longer context and retrieval methods only after the baseline protocol is fixed.
- Avoid adaptive prompt engineering on the test set.

### Clinical safety

- Define prohibited claims and unsupported diagnosis/prescribing output.
- Add human review gates.
- Record every automated verification issue separately from clinician approval.
- Report not just whether the note is plausible, but whether it is safe to review.

## Paper-writing plan

### Recommended title

Use a descriptive title that identifies both the task and the evidence level:

**“A Component-Level Evaluation of Whisper LoRA Adaptation and LLM-Generated SOAP Notes for Synthetic Clinical Dialogues”**

If an independent clinician-labelled cohort is completed, replace “synthetic” with the study population and data source.

### Abstract

Include:

- Objective.
- Dataset and sample size.
- Models or baselines.
- Primary and secondary outcomes.
- Valid structured-output results.
- Clinician or human evaluation results.
- Main limitation.
- Clinical-use statement.

Do not include more results than the paper can support.

### Introduction

- Define the documentation task.
- Explain the need for multilingual and evidence-grounded workflow.
- State the exact research questions.
- Separate transcription, extraction and generation contributions.
- State what is not claimed.

### Related work

- Use evidence-cited recent ASR, clinical-NLP and SOAP-generation literature.
- Separate medical dialogue generation from clinical factuality research.
- Include prior work on negation, structured generation, LLM evaluation and human-AI clinical review.
- Verify every bibliography entry, DOI and dataset licence.

### Methods

Document:

- Dataset preparation and filtering.
- Inclusion/exclusion rules.
- Dataset splits and overlap checks.
- Preprocessing and sequence limits.
- Model revisions.
- LoRA rank and targets.
- Learning rate and stopping criterion.
- Seeds.
- Hardware and software versions.
- Decoding settings.
- Invalid-output handling.
- Scoring implementation.
- Statistical analysis.
- Human review procedure.

### Results

Report:

- Complete denominators.
- Valid and invalid counts.
- All-case and valid-only metrics.
- Matched paired comparisons.
- Confidence intervals.
- Section-level and language-level results.
- Invalid-output diagnostics.
- Human clinical ratings.
- Negative findings and regressions.

### Discussion

Explain:

- What improved.
- What regressed.
- Whether differences are clinically meaningful.
- Which failure modes remain.
- What evidence is absent.
- Dataset and model limitations.
- Applicability to real consultations.

### Limitations

Explicitly state:

- Synthetic or heuristic reference limitations.
- Lack of clinical labels.
- Lack of independent external validation.
- Reused or small ASR cohorts.
- Lack of multi-seed results.
- JSON truncation and structured-output failures.
- No autonomous clinical-use claim.

### Conclusion

Summarize only completed evidence. End with a bounded statement of next steps.

## Required manuscript statements

### Data availability

Provide:

- Public dataset name and version.
- Exact processed-split manifest or dataset card.
- Reproduction scripts.
- Licence and access restrictions.
- Statement about private data.
- Code availability link or repository path.

Do not publish private audio, transcripts, model weights or credentials.

### Code availability

Include:

- Repository URL.
- Commit hash or immutable release.
- Environment/dependency versions.
- Training and evaluation commands.
- Random seeds.
- A link to aggregate outputs.

### Ethics and consent

Include the exact approval or exemption status. For fully synthetic work, identify it clearly and state that no real-patient use was made.

### Conflict of interest

Disclose commercial relationships, model access, compute sponsorship and competing interests.

### Funding

Include grant numbers, institutional funding or a clear “no external funding” statement.

### Author contributions

Use CRediT or the journal's required form.

### Clinical approval

Every generated note should be described as:

> Pending clinician approval until explicitly reviewed and approved by an authorized clinician.

Automated verification issues must not be presented as evidence of human approval.

### AI-generated content disclosure

Follow the final journal's current policy. If the journal uses a disclosure or authorship rule, place the statement in the manuscript and cover letter.

## Reporting and reproducibility package

Before submission, prepare:

1. Dataset card.
2. Model cards.
3. Reproducible environment file.
4. Hardware report.
5. Split manifest.
6. Model revision and adapter hashes.
7. Training logs.
8. Validation and test metrics.
9. Per-example aggregate predictions.
10. Invalid-output diagnostics.
11. Human-review protocol.
12. Human-review raw aggregate.
13. Inter-rater analysis.
14. Statistical analysis code.
15. Figure source files.
16. Figure captions.
17. Supplementary methods and supplementary tables.
18. Cover letter.
19. Ethics statement.
20. Declarations.

Private raw artifacts should remain outside Git and outside the journal package.

## Journal shortlist

### Recommended first target

**BMC Medical Informatics and Decision Making**

**Reasons**

- Strong fit for health information technology, machine learning and implementation evaluation.
- Credible established Springer/BMC route.
- Open access.
- Less ambitious than specialist clinical-AI journals.

**Required additions**

- Clinician-labelled factuality.
- Independent held-out audio or a clearly bounded text-only study.
- Structured-output and invalid-generation analysis.
- Matched baselines and statistical uncertainty.
- Transparent limitations.

### First alternative

**JMIR Medical Informatics**

**Reasons**

- Strong exact fit for clinical NLP and digital-health implementation.
- Explicitly prioritizes translational utility beyond static model performance.
- Established indexing and open-access publishing.

**Required additions**

- Deployment or clinical-workflow relevance.
- External or independent evaluation.
- Human review and implementation evidence.
- Detailed data/code availability.

### Second alternative

**PLOS Digital Health**

**Reasons**

- Strong digital-health and open-science fit.
- Clear submission and reporting guidance.
- Good route for methodological and implementation results.

**Required additions**

- Fully open and auditable reproducibility package.
- Strong external validation.
- Standard PLOS reporting, line-numbered manuscript and data availability.

## BMC Medical Informatics and Decision Making

- **Publisher:** Springer Nature.
- **Official scope:** [Aims and scope](https://link.springer.com/journal/12911/aims-and-scope).
- **Submission guidance:** [Springer submission instructions](https://www.springer.com/journal/12911/submission-guidelines).

### Paper format

- Standard research-article structure.
- Springer/BMC template.
- Vancouver or Springer reference format.
- Separate tables and figures are usually preferred.
- Include methods, results, discussion, conclusions and declarations.

### Submission package

- Main manuscript.
- Cover letter.
- Title page and author declarations.
- Tables and figures.
- Supplementary material.
- Competing interests.
- Funding.
- Ethics statement.
- Data availability.
- Code availability.

### What would increase acceptance

- Clinician-labelled end-to-end evaluation.
- Independent validation dataset.
- Reporting of unsupported and omitted claims.
- Clear differentiation of synthetic and real-clinical evidence.
- Strong limitations and no unsupported safety claims.

### Cost

- Fully open access.
- The 2026 compiled list price was approximately $3,090/€2,690/£2,390, subject to acceptance-date pricing and tax.
- Springer institutional agreements and waivers should be checked for eligibility.

### Indexing

The current indexing status must be verified directly in Scopus, Clarivate and DOAJ before submission. Do not rely on the publisher's marketing page alone.

## JMIR Medical Informatics

- **Publisher:** JMIR Publications.
- **Official scope:** [Focus and scope](https://medinform.jmir.org/about-journal/focus-and-scope).
- **Author instructions:** [Instructions for authors](https://medinform.jmir.org/author-information/instructions-for-authors).
- **Submission:** [Online submissions](https://medinform.jmir.org/author-information/online-submissions).
- **Fees:** [Article processing fees](https://medinform.jmir.org/about-journal/article-processing-fees).

### Paper format

- Original research or implementation report.
- Structured abstract according to article type.
- Clear rationale, methods, results and discussion.
- Explicit real-world relevance and implementation context.
- ORCID and journal declarations.

### What would increase acceptance

- Demonstrate that the system improves or supports a clinical workflow.
- Include clinician review or usability evidence.
- Explain data reuse, reusability and interoperability.
- Report implementation limitations.
- Avoid presenting static model performance as a clinical outcome.

### Cost

- Fully open access.
- One 2026 journal-fee compilation listed approximately $2,750; confirm the current official APC and waivers.

### Indexing

JMIR publishes indexing information on its website. Check the live MEDLINE, PubMed Central, Scopus, Clarivate and DOAJ records before submission.

## PLOS Digital Health

- **Publisher:** PLOS.
- **Official scope:** [Journal information](https://journals.plos.org/digitalhealth/s/journal-information).
- **Submission guidance:** [Submission guidelines](https://journals.plos.org/digitalhealth/s/submission-guidelines).
- **Submission portal:** [Editorial Manager](https://www.editorialmanager.com/pdig).
- **Fees:** [PLOS publication fees](https://plos.org/fees/).

### Paper format

- Initial submission in DOC/DOCX/RTF or PDF; LaTeX as PDF.
- Double-spaced, single-column manuscript.
- Continuous page and line numbering.
- Vancouver reference style.
- Tables placed near the first citation.
- Supporting information uploaded separately.

### Submission package

- Main manuscript.
- Cover letter.
- Figures/tables.
- Supporting information.
- Competing interests.
- Funding.
- Ethics and consent.
- Data availability.
- Code availability.
- Reporting checklist, if applicable.

### What would increase acceptance

- Open-science data and code.
- Publicly reproducible data preparation.
- A clinically meaningful evaluation.
- Transparent failure reporting.
- Clear alignment with open-science practices.

### Cost

- 2026 APC: approximately $3,165 before tax.
- PLOS waivers and Research4Life eligibility should be checked.

## Other credible international options

### Journal of Biomedical Informatics

Use only after completing the paper's scientific-method and clinical-validation additions.

- [Journal](https://www.sciencedirect.com/journal/journal-of-biomedical-informatics)
- [Author guide](https://www.sciencedirect.com/journal/journal-of-biomedical-informatics/publish/guide-for-authors)
- Exact APC, hybrid status and Elsevier guide must be confirmed live.

### npj Digital Medicine

Use only for strong clinical or translational evidence.

- [Journal](https://www.nature.com/npjdigitalmed/)
- [APC and open access](https://www.nature.com/npjdigitalmed/for-authors-and-referees/about/open-access)
- Nature template and reporting checklists are required.

### IEEE Journal of Biomedical and Health Informatics

Suitable if the final paper emphasizes ASR, speech processing or biomedical signal and system architecture.

- [IEEE Xplore journal page](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=6221020)
- Use IEEE double-column template and page limits.
- Confirm APC, overlength charges and the AI-use policy.

### Artificial Intelligence in Medicine

Suitable after strong clinical and methodological validation.

- [Journal](https://www.sciencedirect.com/journal/artificial-intelligence-in-medicine)
- [Author guide](https://www.sciencedirect.com/journal/artificial-intelligence-in-medicine/publish/guide-for-authors)

### International Journal of Medical Informatics

Suitable for a validated evidence-cited clinical documentation system.

- [Journal](https://www.sciencedirect.com/journal/international-journal-of-medical-informatics)
- [Author guide](https://www.sciencedirect.com/journal/international-journal-of-medical-informatics/publish/guide-for-authors)

### DIGITAL HEALTH

A realistic applied digital-health alternative after the additional human and external evaluation.

- [Journal](https://us2.sagepub.com/en-us/nam/journal/digital-health)
- [Submission guidelines](https://www.sagepub.com/docs/default-source/msg/submission-guidelines_-Digital-Health_-sage-journals.pdf)
- Confirm the current APC and indexing.

### Health Informatics Journal

Suitable for practical systems and healthcare-IT evaluation.

- [Journal](https://us2.sagepub.com/en-us/nam/journal/health-informatics-journal)
- [Submission guidelines](https://www.sagepub.com/docs/default-source/msg/submission-guidelines_-health-informatics-journal_-sage-journals.pdf)
- 2026 APC is listed by SAGE as $2,400; confirm local tax and waivers.

## Indian options

### CSI Transactions on ICT

- **Publisher:** Springer/Computer Society of India.
- **Scope:** practical ICT, including healthcare systems.
- [Aims and scope](https://link.springer.com/journal/40012/aims-and-scope).
- **Paper framing:** present as an applied healthcare-ICT and speech/NLP system, not as clinically established AI.
- **Required evidence:** independent evaluation, clinician review and transparent failure reporting.
- **Indexing and APC:** verify live Scopus, Clarivate and open-access policy.

### IETE Journal of Research

- **Publisher:** Taylor & Francis/IETE.
- **Scope:** electronics and telecommunications, including speech, medical electronics and bioinformatics.
- [Official scope PDF](https://iete.org/files/Aims-Scope-JournalofResearch.pdf).
- **Fit:** better for ASR/speech-processing framing than a clinical-SOAP paper.
- **Indexing and APC:** verify live and do not use outdated journal lists.

### Sādhanā

- **Publisher:** Springer/Indian Academy of Sciences.
- **Scope:** engineering sciences and computer science.
- [Aims and scope](https://link.springer.com/journal/12046/aims-and-scope).
- **Fit:** viable for a system-design and ASR methodology paper.
- **Indexing and APC:** confirm before submission.

### Emerging Indian journals

- International Journal of Artificial Intelligence in Medicine.
- Journal of Medical Informatics and Digital Health.

Before submission:

- Verify editorial board history.
- Verify peer-review and publication history.
- Verify Scopus, WoS/SCIE/ESCI, DOAJ or UGC-CARE status directly.
- Confirm APC, tax, colour and page charges.
- Confirm a working submission portal and publisher identity.

New 2026 journals should not be represented as established or indexed unless official current records prove this.

## Journal comparison

| Journal | Primary fit | Evidence needed | Mandatory APC/route | Main advantage | Main risk |
|---|---|---|---|---|---|
| BMC Medical Informatics and Decision Making | Excellent | Clinician-labelled, independent held-out | Fully OA; confirm live APC | Strong realistic first target | High cost and clinical validation gap |
| JMIR Medical Informatics | Excellent | Workflow, external, implementation | Fully OA; confirm live APC | Translational and NLP fit | Static performance is insufficient |
| PLOS Digital Health | Excellent | Open data, external, clinical | Fully OA; confirm live APC | Open-science credibility | Requires strong methods/reproducibility |
| Journal of Biomedical Informatics | High | Strong novelty, clinical validation | Elsevier/hybrid route | Selective methodology venue | Ambitious with current evidence |
| npj Digital Medicine | High | Prospective or external clinical | Fully OA | High credibility | Very demanding |
| IEEE J-BHI | High for ASR | Independent clinical or speech benchmark | IEEE hybrid; confirm charges | Strong engineering credibility | Scope may favor rigorous technical novelty |
| International Journal of Medical Informatics | High | Clinician-reviewed pipeline | Elsevier/hybrid | Direct clinical-informatics fit | High evidence burden |
| DIGITAL HEALTH | High | Human/implementation evaluation | Fully OA | Applied digital-health route | Clinical validation still required |
| Health Informatics Journal | High | System and implementation evidence | Fully OA | Established and moderate cost | Less specialist than JMIR |
| CSI Transactions on ICT | Moderate | Engineering and ASR evidence | Hybrid/route confirm | Indian established route | Clinical-NLP fit is weaker |

## Submission requirements checklist

### Essential before first submission

- [ ] Frozen datasets and split definitions.
- [ ] Independent test set.
- [ ] Gold clinical labels.
- [ ] Two or more clinician reviewers.
- [ ] Inter-rater agreement and adjudication.
- [ ] Unsupported-claim and omission metrics.
- [ ] JSON validity and invalid-output analysis.
- [ ] Matched baselines.
- [ ] Paired tests and confidence intervals.
- [ ] Multiple-seed or robust sensitivity analysis.
- [ ] Model revision and adapter hashes.
- [ ] Data and code availability.
- [ ] Ethics approval or exemption.
- [ ] Consent and privacy statement.
- [ ] Clinician approval workflow.
- [ ] Conflict, funding and author contributions.
- [ ] Cover letter.
- [ ] Journal-specific template.
- [ ] Suggested reviewers, if requested.
- [ ] ORCID IDs, if requested.

### Journal-specific files

- [ ] Manuscript in requested format.
- [ ] LaTeX or Word template.
- [ ] Blinded manuscript, if required.
- [ ] Separate title page.
- [ ] Figures at required resolution.
- [ ] Supplementary data.
- [ ] Reporting checklist.
- [ ] Code availability statement.
- [ ] Data availability statement.
- [ ] Ethics and consent statement.
- [ ] Conflict of interest statement.
- [ ] Funding statement.
- [ ] Author contribution statement.
- [ ] Copyright/publication agreement.

### Final verification

- [ ] Check every factual claim against saved evidence.
- [ ] Separate synthetic, internal-test and real-clinical evidence.
- [ ] Verify every citation and DOI.
- [ ] Verify every dataset licence and attribution.
- [ ] Verify author names, affiliations and ORCIDs.
- [ ] Check abstract word limit.
- [ ] Check reference style.
- [ ] Check page/word limits.
- [ ] Check file type and size limits.
- [ ] Check APC, waiver and institutional agreement eligibility.
- [ ] Check indexing status in live databases.

## Priority action plan

### Month 1: evaluation and data

- Freeze the held-out clinical test set.
- Select and train independent human reviewers.
- Complete extraction and SOAP error annotation.
- Establish the source-evidence adjudication process.
- Complete the independent ASR/ASR-to-SOAP test if audio is included.

### Month 2: experiments

- Add structured-decoding and output-budget comparisons.
- Add matched baselines and ablations.
- Repeat or bootstrap key experiments.
- Fix every test protocol before final test execution.
- Produce aggregate JSON/CSV and immutable figures.

### Month 3: manuscript

- Draft the paper in BMC/medicine format.
- Separate paper claims from the repository status.
- Add a limitations and safety section.
- Produce a data/model card package.
- Complete declarations and ethics statements.

### Final two weeks

- Run all reproducibility checks.
- Freeze the repository commit.
- Verify journal scope and indexing.
- Verify APC and template.
- Ask co-authors to approve the exact final text.
- Submit one journal only.

## Submission sequence

### If the paper is rejected on scope

Move to the next journal with the closest scope. A scope rejection does not require major rewriting if the manuscript is already clinically validated.

### If the paper is rejected on novelty or methods

Add:

- Independent external validation.
- Better baselines.
- Clinical and extraction-labelled outcomes.
- Multi-seed or repeated-run uncertainty.
- A stronger methodological contribution.

Do not simply change journals until the reason for rejection is addressed.

### If the paper is rejected on clinical evidence

Do not downgrade immediately to an engineering journal. First determine whether a new clinician-labelled cohort or a workflow study is required.

### Next journal after rejection

Use this order:

1. BMC Medical Informatics and Decision Making.
2. JMIR Medical Informatics.
3. PLOS Digital Health.
4. DIGITAL HEALTH or Health Informatics Journal.
5. Journal of Biomedical Informatics or International Journal of Medical Informatics after validation.

## Sources

- [BMC Medical Informatics and Decision Making scope](https://link.springer.com/journal/12911/aims-and-scope)
- [BMC submission guidelines](https://www.springer.com/journal/12911/submission-guidelines)
- [JMIR Medical Informatics scope](https://medinform.jmir.org/about-journal/focus-and-scope)
- [JMIR author instructions](https://medinform.jmir.org/author-information/instructions-for-authors)
- [JMIR publication fees](https://medinform.jmir.org/about-journal/article-processing-fees)
- [PLOS Digital Health journal information](https://journals.plos.org/digitalhealth/s/journal-information)
- [PLOS Digital Health submission guidelines](https://journals.plos.org/digitalhealth/s/submission-guidelines)
- [PLOS publication fees](https://plos.org/fees/)
- [Journal of Biomedical Informatics](https://www.sciencedirect.com/journal/journal-of-biomedical-informatics)
- [npj Digital Medicine](https://www.nature.com/npjdigitalmed/)
- [npj Digital Medicine open access](https://www.nature.com/npjdigitalmed/for-authors-and-referees/about/open-access)
- [IEEE J-BHI](https://ieeexplore.ieee.org/xpl/aboutJournal.jsp?punumber=6221020)
- [Artificial Intelligence in Medicine](https://www.sciencedirect.com/journal/artificial-intelligence-in-medicine)
- [International Journal of Medical Informatics](https://www.sciencedirect.com/journal/international-journal-of-medical-informatics)
- [DIGITAL HEALTH](https://us2.sagepub.com/en-us/nam/journal/digital-health)
- [DIGITAL HEALTH submission guidelines](https://www.sagepub.com/docs/default-source/msg/submission-guidelines_-Digital-Health_-sage-journals.pdf)
- [Health Informatics Journal](https://us2.sagepub.com/en-us/nam/journal/health-informatics-journal)
- [CSI Transactions on ICT](https://link.springer.com/journal/40012)
- [IETE Journal of Research scope](https://iete.org/files/Aims-Scope-JournalofResearch.pdf)
- [Sādhanā](https://link.springer.com/journal/12046/aims-and-scope)
