# Judging guidelines: similar rulings (RQ4)

These guidelines say how to judge whether a ruling returned by the similarity
search is relevant to the query ruling. The judgements give the precision at 5
reported for RQ4 in the paper (target: at least 0.6).

## 1. Task

For each **query** (a 2026 ruling of the test set), the search returned five
earlier rulings. For each of the five, answer one question:

> Does this ruling decide **the same legal question** as the query, so that a
> lawyer working on the query would want to read it?

- **1 (relevant)**: the result decides at least one of the main legal questions
  of the query: the same legal rule or institute applied to the same kind of
  situation. The outcome may differ (one appeal granted, the other dismissed):
  a ruling that decides the same question the other way is still relevant.
- **0 (not relevant)**: anything else, including a result that shares only the
  area of law, the code, the type of procedure or general vocabulary.

## 2. Examples

| Query | Result | Judgement |
|---|---|---|
| limitation period of loan instalments | limitation period of loan instalments | 1 |
| limitation period of loan instalments | limitation period of a claim for damages | 0: limitation, but another rule and situation |
| dismissal for just cause: theft by the employee | dismissal for just cause: repeated absences | 1: same institute, same question (is there just cause?) |
| eviction of a tenant for non-payment | eviction for non-payment, outcome reversed | 1 |
| eviction of a tenant for non-payment | res judicata in a lease action | 0: same contract, different question |
| crime of domestic violence: sentence | crime of domestic violence: suspension of the prison sentence | 1 if the query also discusses the sentence, else 0 |
| review of the facts (impugnação da matéria de facto) as the main question | review of the facts as a side point of a contract case | 0 |

A summary with several numbered points can share one of them with the query.
Count it as relevant only if that point is **a main question of the query**,
not a side remark (costs, a generic procedural formula).

## 3. How to judge

1. Read the query summary and write down, in plain words, **every** question
   the court decided, one per numbered point: "the court decided whether…".
   Not only the main one: a result matching any of them counts.
2. For each result, do the same for **every** numbered point, including the
   last ones (long summaries scroll inside their box).
3. Compare. If one sentence "the court decided whether…" fits both rulings,
   it is a **1**. If you can only say "both are about X", it is a **0**.
4. A quick first check: look for the query's **article numbers and key
   terms** in the result. If they appear, read that point closely.
5. Use the full text (link on dgsi.pt) only when a summary is too short or
   unclear to decide. Spend at most 2–3 minutes per result; when still
   unsure, take your best answer and write a note tagged `[borderline]`.
6. Judge each result on its own: there is no quota, all five may be
   relevant, or none.
7. Work alone and without AI assistants. Do not discuss the rulings with
   another judge until everyone has handed in their sheet: some queries are
   judged twice, to measure agreement.

The order of the five results is shuffled and the search scores are hidden,
so the position on the page says nothing about the system's ranking.

## 4. Common traps

The search compares words, so many of its results share words with the
query without sharing its question. These were the most frequent mistakes in
the first sheet judged (which served as a pilot for these rules).

**Look alike, but 0:**

- **Shared term.** Both use the same phrase for different questions: *valores
  mobiliários* in a query on bearer shares and in a result on a bank's duty
  to inform investors; *legal representative* in a query on serving a company
  and in a result on who is bound by a contract.
- **Same theme.** "Both are about who the shareholder is" is a theme; the
  query asked whether a bearer certificate proves ownership, the result
  which spouse counts as the shareholder.
- **Same law, other article.** The same code governs many steps. An article
  on *how* a court decides is not the same question as one on the
  *deadline* to appeal that decision.
- **General principles.** Defence rights, fair trial, *contraditório* and
  similar principles appear in many rulings; look past them to the specific
  mechanism applied.
- **Boilerplate.** A shared closing line such as "(Sumário da
  responsabilidade do Relator)" says nothing about the content.

**Look different, but 1:**

- **Different facts.** A gym and an angle grinder are both judged under the
  same rule on dangerous activities (art. 493(2) CC): same question, 1.
- **Different outcome.** One court says the activity is dangerous, the other
  that it is not: same question, 1.
- **Different article number, same rule.** Laws are renumbered and
  re-enacted: art. 198 of the old Code of Civil Procedure is art. 191 of the
  current one; a special law may repeat a general rule for one area. Check
  what the article regulates before deciding.
- **Match in one point only.** A long result on other subjects counts if
  one of its points decides one of the query's questions.

## 5. Notes

Notes are optional, but they let us explain in the paper why the search
fails. Add one to every 0 whose cause you can name, and to every borderline
or surprising 1, starting with a tag:

| Tag | Use for |
|---|---|
| `[shared term]` | shares only a word or phrase |
| `[same theme]` | shares only the subject, not the question |
| `[same law, other article]` | same code or law, different mechanism |
| `[general principles]` | shares only general principles or rights |
| `[boilerplate]` | probably matched on a formula with no content |
| `[unrelated]` | no visible link |
| `[equivalent rule]` | a 1 despite a different article or law |
| `[borderline]` | defensible either way |

For example: `[shared term] valores mobiliários; result: bank resolution`.

## 6. Practical steps

1. Open your page, `dataset/raw/similarity/<judge>.html`, in a browser. Your
   answers are saved in that browser as you go; you can close and reopen it.
2. When every result is judged, press **Download judgements** and put the
   file, `judgements_<judge>.csv`, in `annotation/similarity/judgements/`.
3. `python scripts/similarity/judging.py collect` merges every judge's file
   into `annotation/similarity/judged.csv` and lists any disagreement.
4. A disagreement on a pair judged twice is settled by a third judge:
   `python scripts/similarity/judging.py tiebreak` writes a small page for
   them (`<judge>_tiebreak.html`); repeat steps 2 and 3.
5. `python scripts/similarity/similarity.py --evaluate annotation/similarity/judged.csv`
   prints the precision at 5, with its 95% interval, and the agreement.
