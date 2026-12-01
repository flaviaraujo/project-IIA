# Naming guidelines: civil topics (RQ2)

The topic model found 12 topics in the summaries of civil rulings. These
guidelines say how to name them. Two group members name every topic
independently; if they give the same name to at least 70% of the topics
(9 of 12), the topics are clear enough for a person to recognise, which is
half of the RQ2 criterion in the paper (the other half is the mean c_v).

## 1. Task

Your sheet is `annotation/topics/naming_<your name>.csv` (open it in
LibreOffice Calc or Excel). For each topic it gives:

- **terms**: the 8 words that weigh most in the topic, most important first;
- **ruling_1 to ruling_3**: the three rulings that belong most to the topic,
  as the case number and a link to dgsi.pt.

Fill in the column **name** with what the topic is about, in 2 to 6 words, in
English or Portuguese: the **legal question or institute**, such as
"rights of way over a neighbour's land" or "validity of a will" (these two
are not among the topics).
Avoid names that fit any civil ruling, such as "civil procedure" or
"appeals".

If you cannot find a common subject, write `no clear topic`. That is a valid
answer, not a failure.

## 2. How to name

1. Read the 8 terms. They are lower case, keep their accents, and
   abbreviations are kept: `cpc` is the Code of Civil Procedure, `cire` the
   insolvency code, `cc` the Civil Code.
2. Open the three rulings and read their **Sumário** (summary) at the top of
   the dgsi.pt page. Do not read the full text unless the summary is unclear.
3. Write the name that covers the three rulings and the terms. When the
   rulings disagree, follow the terms and the majority.
4. Use the column **note** for doubts, such as "two subjects: X and Y".
5. Spend about 1 to 2 minutes per topic: the whole sheet takes 15 to 25
   minutes.

## 3. Rules

- Work alone and **without AI assistants**.
- Do not look at the paper, `results/topics/topics.json` or the topic figure
  and tables: they hold the names we already gave.
- Do not discuss the topics with the other namer until both sheets are
  handed in.

## 4. After both sheets are in

1. `python scripts/topics/naming.py compare --namers <namer 1> <namer 2>`
   puts the two names side by side in `annotation/topics/comparison.csv`.
2. A third person, who did not name the topics, fills in **same** for every
   topic: **1** if both names describe the same legal subject, even in
   different words or languages ("servidão de passagem" and "right of way"), and **0** otherwise. One name more general
   than the other counts as 1 only if the more specific one is a natural
   reading of the general one; `no clear topic` on either side is a 0.
3. `python scripts/topics/naming.py score` writes the result to
   `results/topics/naming.json`.
