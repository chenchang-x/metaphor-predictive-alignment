# Protocol: Contextual Metaphor Interpretation and Downstream Predictive Alignment in Qwen3.5-9B

- Prospective status: fixed before any Qwen3.5 result is generated
- Protocol version: 1.1.0
- Date: 8 September 2026
- Model: `Qwen/Qwen3.5-9B`
- Model revision: `c202236235762e1c871ad0ccb60c8ee5ba337b9a`

## 1. Aim and research questions

This experiment asks whether two behaviours of one language model converge on the same item-level pattern: the text it continues after a metaphorical expression, and the interpretation it explicitly selects when asked. The two measures are kept distinct because an instructed answer is a metalinguistic judgement, whereas ordinary continuation does not ask the model to describe its own linguistic analysis.

**Research question 1: downstream predictive alignment.** After reading a metaphor in context, is the model's sampled set of short continuations closer to the set following the contextually apt interpretation than to the set following an inapt, literal-related alternative?

**Research question 2: convergence between explicit judgement and downstream prediction.** Across items, does a stronger explicit preference for the apt interpretation accompany stronger downstream predictive alignment with that interpretation? This question has two ordered parts:

1. Does the explicit preference measured from the contextual prefix covary positively with downstream alignment?
2. Does the part of that explicit preference added by context remain associated with downstream alignment after accounting for the preference already present when the target is shown alone?

Research question 1 is the primary directional test. Research question 2 is a prespecified secondary analysis. The study is not designed as a model-comparison experiment.

## 2. Materials, analysis units, and notation

The stimuli come from the Metaphor Understanding Challenge dataset (MUNCH) at repository commit `5b78a540705661f49fda693e504250d4a1fc4516` [Tong et al., 2024](https://aclanthology.org/2024.acl-long.193/). Each retained record has three versions that differ only in the marked target expression:

- \(M\): the original metaphorical expression;
- \(A\): the interpretation labelled apt in MUNCH;
- \(I\): the literal-related interpretation labelled inapt in MUNCH.

No new human annotation or manual adjudication is collected. The experiment uses the published MUNCH labels and applies deterministic eligibility rules. A record is retained only if it contains exactly one \(A\) and one \(I\), all three target spans are valid, text outside the target is identical, at least three shared orthographic words follow the target, and all item and source links are complete. Exact duplicate records are removed in ascending integer `i0` order. An orthographic word is a whitespace-delimited unit containing at least one Unicode letter or digit; original case, punctuation, Unicode characters, and spacing are preserved.

The fixed processed dataset contains 880 triple records, 595 target items, and 553 source-sentence clusters. The symbols used throughout are:

| Symbol | Meaning |
|---|---|
| \(t\) | one retained \(M/A/I\) triple record |
| \(s\) | sampling seed, in \(\{11,23,37\}\) |
| \(i\) | a target item identified by `sentence_id`; \(N=595\) |
| \(g\) | a source-sentence cluster identified by `source_sid`; \(G=553\) |
| \(T_i\) | the set of triple records belonging to target item \(i\) |
| \(|T_i|\) | the number of triple records belonging to target item \(i\) |
| \(c\) | a Research Question 1 continuation condition, \(c\in\{M,A,I\}\) |
| \(n\) | a sampled continuation within a condition |
| \(j\) | a Qwen-token position in the sequence currently being computed: a continuation or the shared three-word segment |
| \(v\) | a hidden-state dimension, from 1 to 4,096 |
| \(L_t\) | the number of Qwen tokens in the shared three-word post-target context for triple \(t\) |
| \(q\) | the number of shared post-target orthographic words, \(q=3\) |
| \(h\) | the number of Qwen tokens in each sampled continuation, \(h=5\) |
| \(k\) | the number of continuations per condition and seed, \(k=32\) |

The contextual prefix used in the experiment ends after the first three shared orthographic words following the target. It is not the full source sentence. The number of orthographic words is fixed at three, but its Qwen token count \(L_t\) may vary across records.

Subscripts in the equations act only as addresses. For example, \(t\) identifies the record, \(c\) the condition, \(s\) the seed, \(n\) the continuation, and \(j\) the token position; the subscripts are not quantities being added or multiplied.

## 3. Model and input interfaces

The only checkpoint is the official post-trained `Qwen/Qwen3.5-9B` model at the revision stated above; the Base checkpoint is not used. It is loaded on one graphics processing unit in bfloat16 precision, with eager attention, evaluation mode, no quantisation, and no parameter updating. Hidden states are converted to 32-bit floating point before averaging or distance calculation.

The same weights are accessed through two deliberately separate interfaces:

1. Research Question 1 and the local surprisal baseline use raw causal prefixes with `add_special_tokens=False` and no conversational template.
2. Research Question 2 uses one `user` message rendered with the checkpoint's official chat template, `add_generation_prompt=True`, and `enable_thinking=False`. No custom system message is added. The model does not generate or score a hidden chain of thought; only the fixed visible responses `A` and `B` are scored.

The runtime record stores the checkpoint identity, tokenizer, software versions, graphics processor, numerical precision, and attention implementation needed to reproduce the run.

## 4. Research Question 1: continuation-based alignment

### 4.1 Continuation generation

For each triple and condition \(c\), the raw prefix is the complete left context, the condition-specific target expression, and the same first three post-target orthographic words. From each prefix, the model samples \(k=32\) continuations of exactly \(h=5\) Qwen tokens under each of the three seeds.

| Generation setting | Fixed value |
|---|---:|
| sampling | enabled |
| continuation length \(h\) | 5 Qwen tokens |
| continuations per condition and seed \(k\) | 32 |
| seeds | 11, 23, 37 |
| temperature | 1.0 |
| top-k restriction | none (`top_k=0`) |
| nucleus restriction | none (`top_p=1.0`) |
| early stopping at an end token | disabled |

Temperature 1.0 retains the model's randomness at that scale; `top_k=0` and `top_p=1.0` apply no additional truncation to candidate tokens; disabling early stopping at the end-of-sequence marker ensures that every continuation contains exactly five tokens.

The loop order is seed, then ascending `i0`, then \(M,A,I\). Each random stream is initialised once at the start of a seed and is not reset between condition groups. The formal run therefore contains

\[
880\times 3\times 3=7{,}920
\]

condition-by-seed groups and

\[
7{,}920\times 32=253{,}440
\]

continuations. The first multiplication counts one group for every triple, condition, and seed; the second multiplies those groups by the 32 continuations in each group. Sampling seeds create repeated measurements for stability; they do not create additional independent target items.

### 4.2 Continuation representation

The model produces 4,096 internal values for each generated token. The five token-level columns are averaged coordinate by coordinate so that each continuation has one 4,096-dimensional representation.

Let \(\mathbf e_{tcsnj}\) be the final-layer hidden vector at generated-token position \(j\) for continuation \(n\) from triple \(t\), condition \(c\), and seed \(s\). The continuation representation is

\[
\mathbf r_{tcsn}=\frac{1}{h}\sum_{j=1}^{h}\mathbf e_{tcsnj},
\qquad h=5.
\]

In plain terms, the five 4,096-dimensional token vectors are averaged coordinate by coordinate to produce one 4,096-dimensional vector for the whole short continuation. Only the five generated token identifiers are re-encoded. The experimental prefix, its attention cache, and its original absolute positions are not included in this representation.

### 4.3 Shared reference standardisation

Reference statistics are computed with the same Qwen revision from Natural Stories text distributed by the Incremental Alternative Sampling repository at commit `b2b54eb3bb7decf46b7eff27e61d8b5306f04355`. Documents are tokenised separately. Every length-five Qwen-token window is used with stride one, and no window crosses a document boundary.

For hidden dimension \(v\), let \(\mu_v\) be the mean across all reference windows and \(\sigma_v\) their sample standard deviation. Every experimental vector is transformed as

\[
z_{tcsn,v}=\frac{r_{tcsn,v}-\mu_v}{\sigma_v}.
\]

This subtracts the normal reference value in each dimension and divides by that dimension's ordinary variability. A dimension that naturally varies on a large numerical scale therefore cannot dominate the distance merely because of its scale. A value of \(z=0\) marks the reference mean, while positive and negative values lie above and below it; no single dimension receives an independent linguistic interpretation. The same \(\mu_v\) and \(\sigma_v\) are used for \(M\), \(A\), and \(I\); separate condition-specific standardisation would alter the contrast being tested. Each \(\sigma_v\) must be finite and strictly positive.

### 4.4 Distances between continuation sets

For two standardised vectors \(\mathbf z\) and \(\mathbf z'\), cosine distance is

\[
\delta(\mathbf z,\mathbf z')=
1-\frac{\mathbf z^{\top}\mathbf z'}
{\lVert\mathbf z\rVert_2\lVert\mathbf z'\rVert_2}.
\]

The fraction measures how similarly the two vectors point, irrespective of their overall lengths. Subtracting it from one converts similarity into distance: smaller values mean more similar directions. The numerator is the vector inner product, and each denominator term is an ordinary Euclidean vector length. A zero-length or non-finite vector invalidates the calculation.

For conditions \(X,Y\in\{M,A,I\}\), the set distance within triple \(t\) and seed \(s\) is

\[
d_{ts}(X,Y)=\frac{1}{k^2}
\sum_{n=1}^{k}\sum_{n'=1}^{k}
\delta(\mathbf z_{tXsn},\mathbf z_{tYsn'}),
\qquad k=32.
\]

Here \(n\) indexes a continuation from condition \(X\), while \(n'\) independently indexes one from condition \(Y\). The formula averages all \(32\times32=1{,}024\) cross-condition pairs. The 1,024 distances are components of one set-level measurement, not 1,024 independent observations.

Distances are first averaged across the three seeds,

\[
d_t(X,Y)=\frac{1}{3}\sum_{s\in\{11,23,37\}}d_{ts}(X,Y),
\]

and then across all duplicate triple records belonging to the same target item,

\[
d_i(X,Y)=\frac{1}{|T_i|}\sum_{t\in T_i}d_t(X,Y).
\]

The first equation gives each seed equal weight within a triple. The second gives each retained triple equal weight within its target item. This order prevents repeated samples, seeds, or duplicate records from being treated as independent research units.

### 4.5 Primary effect and inference

The item-level downstream alignment effect is

\[
\Delta_i=d_i(M,I)-d_i(M,A).
\]

A positive \(\Delta_i\) means that metaphor-conditioned continuations are closer to apt-conditioned continuations than to inapt-conditioned continuations. A negative value means the reverse. For example, if \(d_i(M,I)=0.6\) and \(d_i(M,A)=0.4\), then \(\Delta_i=0.2>0\): the metaphor set is closer to \(A\). Because it is a difference between cosine distances, \(\Delta_i\) is dimensionless.

The Research Question 1 estimate is the equal-item mean

\[
\widehat\theta=\frac{1}{N}\sum_{i=1}^{N}\Delta_i,
\qquad N=595.
\]

Here \(\theta\) denotes the average effect in the target population represented by the materials, and \(\widehat\theta\) is its estimate from the 595 retained items. Every `sentence_id` receives the same weight, regardless of how many triple records it contains. A positive \(\widehat\theta\) indicates an aggregate shift towards \(A\) in these materials.

Uncertainty is computed from an intercept-only model, \(\Delta_i=\theta+\varepsilon_i\), using a one-way cluster-robust standard error with the CR1 finite-sample correction. In this expression, \(\varepsilon_i\) is the part of item \(i\)'s effect not explained by the common mean. Items derived from the same source sentence are allowed to be related rather than counted as wholly independent evidence. This changes the estimated uncertainty, not the equal-item mean and not the number of analysed items.

The report contains \(\widehat\theta\), its cluster-robust standard error, a two-sided 95% confidence interval, the one-sided directional test of \(H_0:\theta\leq0\) against \(H_1:\theta>0\), and counts of positive, negative, and zero \(\Delta_i\) values. Here \(H_0\) means that the average effect is not positive, whereas \(H_1\) means that it is positive. The Student \(t\) reference distribution uses \(G-1=552\) degrees of freedom: 553 source clusters minus one, used only to calculate uncertainty.

## 5. Local post-target surprisal baseline

This baseline asks whether the same observed three-word continuation is locally more predictable after \(A\) than after \(I\). It does not rescore model-generated continuations and is not entered into the Research Question 2 regressions.

Let \((w_{t1},\ldots,w_{tL_t})\) be the Qwen tokens that form the shared three-word post-target string. The raw scoring prefix is the complete left context plus the condition-\(c\) target expression and stops at the target boundary; the shared string being scored is not already inside the prefix. Under condition \(c\in\{A,I\}\), its summed surprisal is

\[
U_t^c=-\sum_{j=1}^{L_t}
\log p\!\left(w_{tj}\mid
\text{left context + condition-}c\text{ target},w_{t1},\ldots,w_{t,j-1}\right).
\]

Each term is the negative natural logarithm of the probability assigned to the token that actually occurs. The vertical bar \(\mid\) means “given the text on its right”. Adding the terms gives the negative log probability of the complete shared string. A larger value means that the string is more unexpected. The sum is not divided by \(L_t\), because the estimand is total predictability of the complete shared string. Natural-log information is measured in nats.

The triple-level baseline contrast is

\[
F_t=U_t^I-U_t^A.
\]

A positive \(F_t\) means the same observed post-target string is more predictable after the apt expression. The contrast is averaged within \(T_i\) and reported with the same equal-item and source-clustered uncertainty structure as Research Question 1. It measures local autoregressive fit, not explicit interpretation.

## 6. Research Question 2: matched explicit judgements

### 6.1 Why a separate convergence test is needed

Hu and Levy show that prompted metalinguistic judgements should not be assumed to be interchangeable with quantities read directly from a language model's predictive distribution [Hu and Levy, 2023](https://aclanthology.org/2023.emnlp-main.306/). Their result motivates an empirical comparison between interfaces; it does not supply the present regression or validate hidden-state distance as a probability measure. Accordingly, this study asks whether the explicit and continuation-based measures covary rather than assuming that one represents the other.

Research Question 2 uses matched contextualized-prefix and word-only inputs to distinguish a context-linked shift from a candidate preference that already exists without sentence context. This distinction directly serves the convergence question: it tests whether the contextual part of an explicit judgement, rather than only a standing preference between the two candidate expressions, is related to downstream continuation alignment.

### 6.2 Matched input manipulation

For every triple, the two input conditions use the same candidates, target marker, question, answer format, chat template, candidate-order balancing, and scoring procedure. Only `{task_input}` changes:

- for the contextualized input, it is the complete left context followed by `[TARGET: {m_word}]` and the shared three-word post-target context;
- for the word-only input, it is only `[TARGET: {m_word}]`.

Thus, the contextual condition contains exactly the contextual prefix used by Research Question 1, with the metaphor target marked. It does not contain the remainder of the sentence. Removing the marker characters must reconstruct the Research Question 1 \(M\) prefix exactly.

The user message is fixed verbatim as:

```text
Input:
{task_input}

Which option better matches the meaning of the marked target in the input?

Option A: {candidate_a}
Option B: {candidate_b}

Answer with exactly "A" or "B".
```

The strings `Option A` and `Option B` are answer positions, not the semantic \(A\) and \(I\) conditions. Each triple is presented in two orders: code value `AI` puts the apt candidate first and the inapt candidate second; code value `IA` reverses them. In both orders, the scored response pointing to the apt candidate is tracked by semantic role rather than by its letter label.

**Explicit method adaptation.** The contextualised/decontextualised contrast is adapted from Ye et al. (2026), who compare substitutions generated with a sentence context against substitutions generated from a word alone [Ye et al., 2026](https://aclanthology.org/2026.acl-long.1286/). Their experiment generates multiple replacement words and measures overlap or embedding similarity with an Anchor Score. The present experiment does neither. It holds the published MUNCH \(A/I\) candidates fixed, scores the teacher-forced responses `A` and `B`, balances candidate order, and relates the context-minus-word score to continuation alignment. The matched template, preference difference, and regression are therefore project-specific adaptations rather than replications of Ye et al.'s metric.

### 6.3 Teacher-forced preference scores

For each prompt, the complete visible response `A` and the complete visible response `B` are appended separately. Teacher forcing means that the model is given each candidate response token and its log probability is read from the preceding position; no answer is sampled. The prompt token sequence must remain an exact prefix after the response is appended, both responses must contribute at least one token and have equal token counts, and the combined sequence must fit the model context window.

For each candidate order, first calculate one response difference:

\[
\text{response difference}
=\log p(\text{complete apt-selecting response})
-\log p(\text{complete inapt-selecting response}).
\]

The \(\log p\) of a complete response is the sum of the natural-log probabilities of all its
tokens, measured in nats. A positive response difference means stronger support for the
apt-selecting answer; a negative value means stronger support for the inapt-selecting answer. It is
not a probability and is not bounded between zero and one.

For each input form, the apt-first and inapt-first response differences are averaged first to reduce
a fixed preference for Option A, Option B, the first position, or the second position. All repeated
records belonging to the same target item are then averaged with equal weight. This averaging gives
two base item-level scores:

\[
\begin{aligned}
S_{\mathrm{context},i}&=\text{the contextual mean response difference for item }i,\\
S_{\mathrm{word},i}&=\text{the word-only mean response difference for item }i.
\end{aligned}
\]

A positive \(S_{\mathrm{context},i}\) means that the model favours the candidate labelled apt in
MUNCH under the contextualized prefix. A positive \(S_{\mathrm{word},i}\) means that the model
favours that same candidate without the sentence; it is not treated as proof that the candidate is
independently “correct” in the word-only condition.

The context-linked increment is

\[
C_i=S_{\mathrm{context},i}-S_{\mathrm{word},i}.
\]

A positive \(C_i\) means that adding the contextual prefix shifts the explicit preference towards the apt candidate. For example, a word-only score of 0.8 nats and a contextualized-prefix score of 1.5 nats give \(C_i=0.7\) nats; 0.7 is the preference shift after context is added. Subtraction fully removes the earlier preference only if it remains a same-sized baseline shift after context is added. The subtraction does not remove every possible lexical effect.

The 880 formal triples crossed with two input conditions and two candidate orders produce 3,520 prompt-order rows. Scoring both complete responses in every row produces 7,040 response scores. These are measurements contributing to 595 item scores, not 7,040 independent observations.

### 6.4 Regression models

Explicit scores are computed and saved before they are joined one-to-one with \(\Delta_i\) by `sentence_id`. Target membership and `source_sid` must agree across the two data streams. The following two models are fitted to the same 595 target items and 553 source clusters.

The total-association model is

\[
\text{M0:}\qquad
\Delta_i=\alpha_0+
\beta_{\mathrm{overall}}S_{\mathrm{context},i}+
\varepsilon_i^{(0)}.
\]

The intercept \(\alpha_0\) is the baseline \(\Delta_i\) when the contextual explicit score is zero
and is not the focal quantity. \(\beta_{\mathrm{overall}}\) is the overall-association slope: the
mean change in \(\Delta_i\) for a one-nat increase in the contextual explicit score. A positive
value means that items with stronger apt explicit judgements tend to show stronger apt-aligned free
continuations; zero means no linear association; and a negative value means opposite-direction
variation. \(\varepsilon_i^{(0)}\) is the item variation not described by this line.

The context-increment model is

\[
\text{M1:}\qquad
\Delta_i=\alpha_1+
\beta_{\mathrm{context}}C_i+
\beta_{\mathrm{word}}S_{\mathrm{word},i}+
\varepsilon_i^{(1)}.
\]

The intercept \(\alpha_1\) is the baseline \(\Delta_i\) when both scores are zero and is not the
focal quantity. \(\beta_{\mathrm{context}}\) is the context-association slope: among items with the
same word-only score, it gives the mean change in \(\Delta_i\) for a one-nat larger context
increment. A positive value means that a larger context-induced explicit shift tends to accompany
stronger apt-aligned free continuations; zero means no such linear association; and a negative value
means opposite-direction variation. \(\beta_{\mathrm{word}}\) only adjusts for word-only candidate
preference and is not treated as an independent finding about metaphor understanding.
\(\varepsilon_i^{(1)}\) is the item variation not described by the model.

The three quantities \(S_{\mathrm{context},i}\), \(S_{\mathrm{word},i}\), and \(C_i\) cannot all be
entered as predictors in one model because the first is exactly the sum of the other two. If all
three were included, the same prediction could be produced by multiple coefficient combinations,
so the individual coefficients would not have unique meanings. Model M1 uses \(C_i\) and
\(S_{\mathrm{word},i}\), which contain the same information without this exact redundancy.

Both models use ordinary least squares, selecting coefficients that minimise squared prediction errors over the 595 items. For uncertainty, items from the same source sentence are not counted as wholly independent evidence; CR1 standard errors are clustered over the 553 `source_sid` groups. CR1 changes standard errors, confidence intervals, and \(p\) values, but not the regression coefficients. The exact calculation is retained in the technical appendix; matrix knowledge is not needed to understand the research question.

For every coefficient, report the point estimate, cluster-robust standard error, two-sided 95% confidence interval, and two-sided \(p\) value. Also report \(R^2\), the proportion of the observed variation in \(\Delta_i\) described by the fitted linear model. Inference uses the Student \(t\) distribution with \(G-1=552\) degrees of freedom.

For \(\beta_{\mathrm{overall}}\) and \(\beta_{\mathrm{context}}\), a positive point estimate
establishes only the observed direction. If its 95% confidence interval crosses zero, the data remain
compatible with positive, null, or negative association. A 95% confidence interval wholly above
zero may be described as clear positive evidence for the corresponding association. The
total-association model is interpreted first. The context-increment model then asks whether the
relationship contains a component associated with context-induced preference change; it does not
rewrite the overall result. If the total association is uncertain but the confidence interval for
\(\widehat\beta_{\mathrm{context}}\) lies wholly above zero, only the narrower positive association
after controlling word-only preference is reported, not a positive total cross-task association.

### 6.5 Functional controls

Before formal scoring, 12 unambiguous controls from this project are run through both input conditions, both candidate orders, and both answer strings. Every score must be finite and all token-boundary checks must pass. At least 8 of the 12 order-balanced contextual scores must be positive. This gate checks that the contextual instruction-and-scoring interface can express the intended preference. The word-only condition is checked for completeness and finite scores but has no correctness gate, because a target shown without context does not supply an independently correct interpretation. Controls are excluded from formal estimates.

Correct control responses show only that the explicit-judgement measure works in the intended
direction. Agreement with generation must still be tested by the cross-task slopes over the 595
formal items; the controls establish neither agreement nor dissociation.

## 7. Interpretation and construct limits

The matched word-only condition addresses a specific lexical alternative: a high contextual score may partly reflect a standing preference for one candidate's identity, familiarity, form, or relation to the isolated target. Measuring that preference with the same prompt and candidates allows the observed context-linked shift to enter Research Question 2 directly.

\(C_i\) subtracts the measured word-only score, and M1 additionally includes
\(S_{\mathrm{word},i}\). Neither step removes lexical-by-context interactions: candidate frequency,
tokenisation, spelling, semantic similarity, and conventional association may change their effects
when a candidate occurs in sentence context. Such interactions remain inside \(C_i\). The analysis
therefore supports a claim about context-specific cross-task alignment, not a claim that every
lexical influence has been removed.

The \(I\) candidate also combines two properties: it is labelled as an incorrect interpretation and may be less plausible in the surrounding context. Because these properties are not manipulated independently, neither \(\Delta_i\), \(C_i\), nor \(\beta_{\mathrm{context}}\) identifies a pure metaphor-interpretation effect. Isolating such an effect would require candidates or conditions that vary interpretation while independently matching general contextual plausibility, which the present materials do not provide.

Finally, a positive association does not show that explicit question answering can replace generation-based evaluation. It does not establish item-by-item agreement, equality of the two measurement scales, a causal effect of explicit interpretation on generation, or equivalence to human linguistic or cognitive processing. The licensed conclusion is narrower: within these materials and this model, the explicit preference and the short-continuation representation vary together across target items, with the context-increment model determining whether that relation includes a context-linked component beyond the measured word-only preference.

## 8. Execution gates and remote compute

All Qwen inference is run on RunPod because the local machine cannot support the model workload. The deployment plan begins with a smoke test on one on-demand 32 GB RTX 5090 in Secure Cloud using the official RunPod PyTorch 2.8 template. A 24 GB RTX 4090 may be considered only if it independently completes the same smoke test and memory gate. If 32 GB is insufficient, the run moves to one available 48 GB graphics processor, such as an L40S, RTX A6000, or A40, without changing any scientific parameter. A formal run must use the same graphics-processor model that passed its smoke test.

Before a formal run, the pipeline must establish all of the following:

1. the fixed model revision and the expected 880 triples, 595 items, and 553 source clusters load correctly;
2. unit tests and all Research Question 1, surprisal, and Research Question 2 token-boundary checks pass;
3. a three-triple Research Question 1 smoke test yields 27 condition-by-seed groups and 864 continuations;
4. the shared reference mean and standard deviation each contain 4,096 finite values, and every standard deviation is positive;
5. smoke distances aggregate in the specified seed-to-triple-to-item order;
6. the 12-control Research Question 2 gate passes; and
7. representative timing benchmarks cover the input-length distribution and include the longest input for continuation generation, surprisal, and matched explicit scoring.

The longest Research Question 1 prefix is also run once with 32 returned continuations after resetting peak-memory counters. The maximum permitted peak reserved memory is

\[
\min\!\left(
\text{measured total GPU memory}-2\ \mathrm{GiB},
\left\lfloor0.92\times\text{measured total GPU memory}\right\rfloor
\right).
\]

Here GiB means gibibytes, \(\min\) selects the smaller permitted peak, and the floor brackets round down. Consequently, the rule leaves whichever safety reserve is larger: 2 gibibytes or 8% of the device. If total memory cannot be read, peak reserved memory exceeds this limit, or any smoke stage runs out of memory, the formal run is not started on that configuration. Inventory and hourly price are operational variables rather than scientific parameters. Expected cost is calculated from the current on-demand price and the smoke-based upper runtime estimate before the formal run begins.

## 9. Project and data isolation

The local project root is
`D:\CU\Research\qwen3p5-9b-metaphor-predictive-alignment`; the RunPod root is
`/workspace/qwen3p5-9b-metaphor-predictive-alignment`. A dedicated 50 GB Network Volume named
`qwen35-9b-metaphor-data` is mounted at `/workspace`. The container disk is 30 GB and is used only for the container and temporary environment.

The source bundle contains only this project's fixed code, processed inputs, controls, vendored source material, and the bilingual and English protocol files. The model snapshot is downloaded into this project's dedicated cache. Qwen token identifiers, reference statistics, continuations, run-state checkpoints, intermediate tables, and results are created inside this project root. Run identifiers begin with `munch-qwen3p5-9b-`; model-run and result-artifact schema identifiers use the `qwen3.5-9b` namespace. No model-dependent artifact from another experiment is read, resumed, or merged. Deleting a Pod must not delete the Network Volume; results are copied to the local project before the Pod is terminated.

## Appendix: exact CR1 calculation

This section is retained only for exact reproduction and may be skipped on a first reading. Let
\(\mathbf X\) contain the intercept and predictors, \(\mathbf X_g\) contain the item rows from source
sentence \(g\), \(\widehat{\boldsymbol\varepsilon}_g\) contain that source's residuals, and \(K\) be
the number of coefficients: two in the total-association model and three in the context-increment
model. The CR1 covariance matrix is

\[
\widehat{\mathbf V}_{\mathrm{CR1}}=
\frac{G}{G-1}\frac{N-1}{N-K}
(\mathbf X^\top\mathbf X)^{-1}
\left(
\sum_{g=1}^{G}
\mathbf X_g^\top\widehat{\boldsymbol\varepsilon}_g
\widehat{\boldsymbol\varepsilon}_g^\top\mathbf X_g
\right)
(\mathbf X^\top\mathbf X)^{-1}.
\]

The calculation first combines errors within each source sentence and then aggregates across
sources; the first two ratios correct for the finite number of clusters. Diagonal entries are
coefficient variances, whose square roots are standard errors. The calculation does not change the
regression coefficients.

## References

- Hu, J. and Levy, R. (2023). [Prompting is not a substitute for probability measurements in large language models](https://aclanthology.org/2023.emnlp-main.306/). *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 5040–5060.
- Tong, X., Choenni, R., Lewis, M. and Shutova, E. (2024). [Metaphor Understanding Challenge Dataset for LLMs](https://aclanthology.org/2024.acl-long.193/). *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*, 3517–3536.
- Ye, F., Wang, S., Chao, L. S. and Wong, D. F. (2026). [Probing Semantic Alignment, Lexical Invariance, and Syntactic Influence in LLM Metaphor Processing](https://aclanthology.org/2026.acl-long.1286/). *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics*, 27914–27932.
