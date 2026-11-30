# Updated paper review — five-page revision

Reviewed the supplied PDF `Voice_to_SOAP__A_Modular_Framework_for_Automated_Clinical_Documentation__1_.pdf`
(compiled 30 November, five pages), including visual inspection of pages 3–4.
This is a review of that revision, not an edit to its PDF or unseen LaTeX source.

## Assessment

Keep this version as the base. The contribution is now explicit, Stage 7 has
an actual method and protocol, the latest results are present, attribution
literature is discussed, and the conclusion states the observed false-support
failure rather than only listing modules. The numerical results match the
published artifacts: 20/24 controls, 17/21 semantic-only agreement, 308 spans,
277/23/4/4 verdicts, 18 additional numeric alerts and 49 distinct flagged spans.
The abstract is approximately 216 words by column-aware PDF extraction.

The remaining research limitation is substantive, not cosmetic: the audit uses
a small diagnostic control set and ten selected notes, without clinician labels
or comparison against an independent verifier. The revised paper acknowledges
this appropriately. Present it as an engineering/evaluation study; stronger
wording cannot establish clinical validation or broad novelty.

## Priority corrections

### 1. Separate the controlled false support from same-model selection risk

In Section V-D (page 4), the sentence ending “particularly when one model
performs both evidence selection and semantic judgment” suggests an explanation
that the controlled experiment did not test. The question control supplied its
citation directly: the verifier judged it, but a source-selection model did not
choose that citation. Same-model selection/judgment is an additional limitation
of the saved-note audit, not an established cause of the control failure.

Replace that sentence with:

> Thus source-reference integrity did not guarantee semantic support. In the
> saved-note audit, using the same model for evidence selection and judgment
> introduces an additional risk of correlated errors.

Keep the concrete question-versus-statement example and the admission that its
automatic-clear flag was true. Those are useful, specific findings.

### 2. Explain the numeric check's actual scope

The paper reports 18 alerts correctly but needs one sentence distinguishing
them from medication/dose verification. Add to Section VI:

> Numeric alerts compare digit-token inventories; they do not validate signs,
> unit equivalence, frequency, clinical ranges or drug–dose associations.

In Section III-C, replace “Independent lexical numeric mismatches” with
“Separately computed lexical numeric mismatches.” This describes the code
without suggesting statistical independence. Keep the 18 alerts separate from
the 31 non-supported model verdicts; their disjointness is observed in this run,
not guaranteed for every future run.

### 3. Fix table readability

On page 4, Tables II–III are crowded by the repeated full generation names.
In Table II the longest model label nearly touches the validity column. In
Table III the Fact Augmented and Total numeric columns are too close, making
values such as `10` and `18` difficult to distinguish.

Use “Transcript-only LoRA” and “Fact-augmented LoRA” in Table II. Use short
column headers “Transcript”, “Fact” and “Total” in Table III, defining them in
its caption. These still correspond to the paper's existing named approaches;
another global naming rewrite is unnecessary. Preserve reasonable column
padding rather than shrinking an oversized table to unreadable type.

### 4. Restore a legible architecture legend

Figure 1's legend text at the lower right is very pale against white. Use black
text for “Executed” and “Pilot / limited,” with colored swatches. In TikZ, apply
`text=black` to the label nodes, not just the swatch borders. Check the exported
figure at actual page size. Its arrows and stage ordering are otherwise clear.

### 5. Complete the terminology cleanup

The discussion mostly uses “structured-output validity,” but JSON remains in
Section III-C and Section IV-B. If following the mentor's requested wording,
replace it with “required four-section structure” or “structured-output parsing.”
For Stage 7, a precise opening is:

> We first verify that all four required SOAP sections are present and contain
> text values. ROUGE-L is used only for offline reference overlap.

Retain exact serialization details in reproduction instructions. Do not imply
that ROUGE-L is a runtime source-support check.

## Useful final refinements

- Add a repository/artifact pointer in the implementation or reproducibility
  paragraph. The paper calls the framework reproducible but does not currently
  link its code and aggregate results. Use
  `https://github.com/ananyamx114/voice_to_SOAP_notes_nlp_BtechProject`
  and identify the dated experiment artifacts; do not imply that private model
  backups or raw dialogues are bundled in Git.
- In the abstract, “three successive multilingual LoRA experiments covering
  English, Hindi and Marathi” is clearer than language that could be read as
  one separately trained adapter per language.
- The current Figure 2 remains an illustrative candidate-extraction example;
  it is not a generated SOAP example. Add one compact source-linked generated
  note excerpt from the ongoing audio demonstration **only after it completes**.
  Label it an illustrative synthetic case and preserve any review flags. Do not
  retroactively describe the ten-note reference-transcript audit as audio-based.
- If space is tight, shorten the repeated full generation names and historical
  setup narrative before cutting the audit protocol, limitations or failure case.
- The exported PDF is five pages. Check the selected venue's actual page rule;
  the document's length alone does not establish compliance.

No major restructuring is needed. The strongest defensible message is that the
system makes review decisions and their supporting source text inspectable,
while demonstrating why source links and fluent model explanations cannot
replace human clinical review.
