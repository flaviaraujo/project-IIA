# Annotation guidelines: cited legal provisions

These guidelines say how to annotate, by hand, the legal provisions cited in a
ruling. The annotations are the gold standard against which the extractor of
cited provisions is measured with precision and recall (RQ3 in the paper).
Two annotators who follow them on the same ruling should write the same rows.

Sample and texts: `python scripts/annotation/annotation_sample.py` (see the README).

## 1. Task

For each ruling of the sample, read its two parts:

- **summary**: the summary (*Sumário*) of the ruling, whole;
- **passage**: a passage of the full text, whole paragraphs of at least 500
  words starting at a random paragraph.

Both are in the local file `dataset/raw/annotation/<order>_<id>.txt`
(order with three digits, e.g. `001_…`; pilot `p1_…`). Write
down every **article of a legislative act** that the part cites, in the
canonical form of Section 2. Only the text of the part counts: a provision
cited just before or after the passage is not annotated.

Each part is annotated on its own. We compare the **set of distinct
provisions per part**: a provision cited five times in the passage is one
row; a provision cited in the summary and in the passage is two rows, one
per part. Every distinct canonical form is a row: "art. 57.º" and "art.
57.º, n.º 1" in the same part give `LAD:57` and `LAD:57/1`.

## 2. Canonical form

```
<ACT>:<article>[-<suffix>][/<number>[/<letter>]]
```

| Cited as | Canonical |
|---|---|
| artigo 483.º do Código Civil | `CC:483` |
| art. 410.º, n.º 2, al. c), do CPP | `CPP:410/2/c` |
| art. 32.º/2 da Constituição da República Portuguesa | `CRP:32/2` |
| artigo 829.º-A do C. Civil | `CC:829-A` |
| artigo 640.º, n.ºs 1 e 2, do CPC | `CPC:640/1`, `CPC:640/2` |
| art.º 11.º da Lei n.º 34/87, de 16 de Julho | `L34/1987:11` |
| artigo 34.º do Decreto-Lei n.º 135/99 | `DL135/1999:34` |

- Write the number (*n.º*) and the letter (*alínea*) when the text gives
  them. The main score compares articles only (`CPP:410`); the finer level is
  scored separately.
- A letter cited without a number ("art. 8.º, als. a) e b)") has no place in
  the canonical form: write the article only (`DL446/1985:8`), with a `note`.
- Ordinal signs, dots and spaces go: `483.º`, `483º`, `483°` are all `483`.
  Letters of an article number keep their case: `829.º-A` is `829-A`.
- Acts without a code name: type + number + **four-digit** year, as in
  `L34/1987`, `DL135/1999`, `L41/2013`. Types: `L` (Lei), `LO` (Lei
  Orgânica), `DL` (Decreto-Lei), `DLR` (Decreto Legislativo Regional),
  `DR` (Decreto Regulamentar), `P` (Portaria). The number of an act keeps
  its letter: "Portaria n.º 350-A/2025" is `P350-A/2025`.

### Codes

| Code | Act | Variants seen |
|---|---|---|
| `CC` | Código Civil | Código Civil, CC, C.C., C. C., Cód. Civil, C. Civil, C.Civil, CCivil |
| `CPC` | Código de Processo Civil (2013) | CPC, C.P.C., CPCivil, C.P.Civil, NCPC, Cód. de Proc. Civil |
| `CPC1961` | Código de Processo Civil before 2013 | "anterior CPC", "CPC de 1961", "CPC revogado" |
| `CP` | Código Penal | Código Penal, CP, C.P., Cód. Penal |
| `CPP` | Código de Processo Penal | CPP, C.P.P., CPPenal |
| `CRP` | Constituição da República Portuguesa | Constituição, CRP |
| `CT` | Código do Trabalho | CT, Cód. do Trabalho |
| `CPT` | Código de Processo do Trabalho | CPT, C.P.T. |
| `CIRE` | Código da Insolvência e da Recuperação de Empresas | CIRE, C.I.R.E. |
| `CSC` | Código das Sociedades Comerciais | CSC, C.S.C. |
| `CE` | Código da Estrada | CE, C. Estrada |
| `CPA` | Código do Procedimento Administrativo | CPA |
| `RCP` | Regulamento das Custas Processuais | RCP |
| `NRAU` | Novo Regime do Arrendamento Urbano | NRAU |
| `RGPTC` | Regime Geral do Processo Tutelar Cível | RGPTC |
| `RGCO` | Regime Geral das Contraordenações (DL 433/82) | RGCO, RGCOC |
| `CCP` | Código dos Contratos Públicos | Código dos Contratos Públicos |
| `LAD` | Lei Antidopagem no Desporto (Lei 81/2021) | LAD, Lei n.º 81/2021 |
| `LCS` | Lei do Contrato de Seguro | LCS, Lei do Contrato de Seguro, Regime Jurídico do Contrato de Seguro, RJCS |
| `EAJ` | Estatuto do Administrador Judicial (Lei 22/2013) | EAJ, Estatuto do Administrador Judicial, Lei n.º 22/2013 |
| `RDSP` | Regulamento de Dispensa de Segredo Profissional (Ordem dos Advogados, Regulamento 94/2006) | Regulamento de Dispensa de Segredo Profissional |
| `CEPMPL` | Código da Execução das Penas e Medidas Privativas da Liberdade | CEPMPL, CEP, Código de Execução das Penas e Medidas Privativas da Liberdade |
| `LOSJ` | Lei da Organização do Sistema Judiciário (Lei 62/2013) | LOSJ |
| `LDC` | Lei de Defesa do Consumidor (Lei 24/96) | Lei da Defesa do Consumidor, Lei n.º 24/96 |
| `LAV` | Lei da Arbitragem Voluntária (Lei 63/2011) | LAV |
| `CPPT` | Código de Procedimento e de Processo Tributário | CPPT |
| `CRPREDIAL` | Código do Registo Predial (not `CRP`, the Constitution) | C.R.Predial, CRPredial, Código do Registo Predial |
| `LAT` | Lei dos Acidentes de Trabalho (Lei 98/2009) | LAT, Lei dos Acidentes de Trabalho, Lei n.º 98/2009 |
| `EMJ` | Estatuto dos Magistrados Judiciais | EMJ, Estatuto dos Magistrados Judiciais |
| `LPCJP` | Lei de Protecção de Crianças e Jovens em Perigo (Lei 147/99) | LPCJP |
| `NRFGS` | Novo Regime do Fundo de Garantia Salarial (DL 59/2015) | Novo Regime do Fundo de Garantia Salarial, with or without "(Decreto-Lei n.º 59/2015)" after it |

An act not in the table: if the text abbreviates it, write the abbreviation
in capitals without dots (`C.R.Predial` → `CRPREDIAL`); if it gives only the
full name, write the initials of its words without "de", "da", "do", "dos",
"das", "e" (Código dos Contratos Públicos → `CCP`). Note the act and add it
to this table, with an example, after the pilot round. Beware: `CP` (Penal Code) ≠ `CPP` ≠ `CPC`; `C.P.` is the
Penal Code.

A code approved by a decree-law is cited by its code name when the text uses
it: "artigo 17.º do CIRE" is `CIRE:17`. "artigo 1.º do Decreto-Lei n.º
53/2004" is the decree-law itself, `DL53/2004:1`.

## 3. What counts

1. Articles of Portuguese legislation: codes, laws, decree-laws, regulations
   with a number (Section 2).
2. Revoked provisions and provisions cited in an older wording ("na redacção
   anterior à Lei n.º 41/2013") are the same article: `CPC:…` or `CC:…`.
   Only the old Civil Procedure Code has its own code (`CPC1961`), because
   its article numbers differ from those of the current one.
3. Citations in quoted text, e.g. the decision of the lower court or a
   party's grounds transcribed in the ruling: they are in the text a lawyer
   reads, so they count.

## 4. What does not count

1. **Articles of the parties' pleadings**: "artigo 1.º da petição inicial",
   "artigos 43.º a 48.º da PI", "art.º 5.º da contestação". These are
   numbered paragraphs of a pleading, not law. Likewise the *artigos
   matriciais* of a property ("inscrito na matriz sob o artigo ...88") and
   other numbers of the case file (*fls.*, *documento n.º*, *apenso*).
2. **Numbered facts and paragraphs of the ruling itself**: "3.º – A 1.ª ré
   não realizou …".
3. **Case law and legal writing**: "Ac. do STJ de 10.03.2022", "Antunes
   Varela, Código Civil Anotado, p. 483".
4. **EU law and international conventions** (TFUE, CEDH, Diretiva,
   Regulamento (UE), Convenção …): not scored. Write them with the prefix
   `EU:` and the act as written (`EU:CEDH:6`), so that we can count them.
   A paragraph sign is a number ("artigo 6.º, §1º, da CEDH" →
   `EU:CEDH:6/1`); an act cited only by number is written with it
   ("artigo 7.º do Regulamento (UE) n.º 1215/2012" → `EU:Reg1215/2012:7`
   — the act, then the article). The act named without an article ("o
   Regulamento (UE) n.º 1215/2012 é diretamente aplicável") gives no row.
5. **An article whose act cannot be told** (Section 5, rules 4 and 5):
   write `?:<article>` (`?:615`). Not scored.
6. **A number without an article**: "o n.º 4 prevê …", "(no seu n.º 1)",
   "ex vi n.º 4". No article is cited, so there is no row, even if the
   article is clear from the sentence before. "O n.º 2 do mesmo artigo 5.º"
   does cite the article and is annotated (`NRFGS:5/2`).
7. **Texts that are not legislation**: a clause of a collective agreement
   ("cláusula 15.ª do contrato coletivo …"), the regulation of an
   arbitration centre, a contract or its general conditions. They are not
   articles of a legislative act. A part with nothing else gets `NONE`,
   with a `note`.
8. **An act only named**: "o Regulamento (UE) n.º 1215/2012", "o
   Decreto-Lei n.º 257/95" with no article cited give no row.

## 5. Hard cases

1. **Lists**: "arts. 70.º e 71.º do CC" → `CC:70`, `CC:71`.
2. **"todos do", "ambos do"**: "arts. 73.º, n.º 1, 74.º, n.º 1, e 78.º, n.º 5,
   todos do CSC" → `CSC:73/1`, `CSC:74/1`, `CSC:78/5`.
3. **Ranges**: "artigos 34.º a 37.º do CPC" → `CPC:34`, `CPC:35`, `CPC:36`,
   `CPC:37`. Write out every article of the range. Ranges of numbers and
   letters likewise: "art. 71.º, n.º 2, als. a) a f), do CP" → `CP:71/2/a`,
   `CP:71/2/b`, …, `CP:71/2/f`, and numbers: "art. 34.º, n.ºs 1 a 3, da Lei
   n.º 34/2004" → `L34/2004:34/1`, `L34/2004:34/2`, `L34/2004:34/3`.
4. **"ex vi"**: "art. 608.º, n.º 2, ex vi art. 663.º, n.º 2, ambos do CPC" →
   `CPC:608/2`, `CPC:663/2`.
5. **"do mesmo diploma", "do mesmo Código", "do citado diploma"**: the act
   named last before it, in the same part. Not found in the part → `?:<article>`.
   Exception: an act that is named only inside a quotation of another act
   (a quoted article that says "artigo 24.º do Código da Insolvência …")
   does not count as the act named last, when the sentences around the
   quotation are all about another act ("Lê-se ainda, no art.º 5.º, n.º 1,
   do mesmo diploma" after quotations of the NRFGS → `NRFGS:5/1`). Write a
   `note`.
6. **No act named**: "nos termos do art. 615.º" → the act named last before
   it, in the same part (as in rule 5), even paragraphs earlier ("O artigo
   131.º do Código Penal …" and later "O artigo 132.º, n.º 1 refere …" →
   `CP:131`, `CP:132/1`). If the text makes clear that the article belongs to
   another act, that act, with a `note`. No act named before it in the
   part → `?:<article>`. Generic words ("a lei penal", "o legislador") and
   book titles ("Comentário Conimbricense do Código Penal") do not name an
   act. If the act named last is clearly implausible for that article (e.g.
   a Portaria mentioned in passing, before "art. 374.º, n.º 1" in a paragraph
   on documentary evidence), write `?:<article>` with a `note` that says
   which act the rule gives and why it was not used. Do not replace it with
   the act you know is right: that is legal judgement (see rule 7). This is
   a rare, note-based exception.
7. **Typos**: "artigos 34.ç a 37.º", "artigo 26., n.º 6" → the intended
   article, with a `note`. A typo is a misspelt form only: an act that
   seems wrong is written as cited ("art. 344.º, n.º 2 do CPC" →
   `CPC:344/2`), with a `note`.
8. **Annexes**: "artigo 3.º do anexo ao DL 268/99" → `DL268/1999:3`, note
   `annex`.
9. **Cut at the passage boundary**: the passage holds whole paragraphs, so a
   citation is never cut. If the act is named only in a paragraph outside
   the passage, rule 5 or 6 applies (`?:<article>`).
10. **"e seguintes", "e segs.", "ss"**: the first article only, with a
    `note` ("arts. 120.º e segs. do CIRE" → `CIRE:120`). The text does not
    say where the articles end, so they are not written out as a range
    (rule 3).
11. **Numbers and letters in a list**: a letter belongs to the number just
    before it; a number without a letter after it is a row on its own.
    "arts. 131.º e 132.º, n.ºs 1 e 2, als. c) e d), do CP" → `CP:131`,
    `CP:132/1`, `CP:132/2/c`, `CP:132/2/d`. Numbers belong to the article
    just before them, not to the whole list. Write a `note` when the text
    could be read otherwise.
12. **One act, one code**: an act cited sometimes by its name and sometimes
    by its number in the same ruling has one code (the one of the table:
    "Lei n.º 98/2009" and "LAT" → `LAT`; "Lei n.º 24/96" and "Lei da Defesa
    do Consumidor" → `LDC`). A decree-law that only *approves* a code is a
    different act (Section 2): "artigo 128.º do Decreto-Lei n.º 72/2008" is
    `DL72/2008:128`, even if "artigo 128.º da LCS" is `LCS:128` in the same
    ruling.
13. **An act that is not in the table and cannot be**: a code revoked
    before the current one with other numbers, other than the old CPC (e.g.
    the *Código Civil de Seabra*, 1867), is written `?:<article>` with a
    `note` that names it.

When a case is not covered, choose, write a `note`, and raise it at the next
discussion; the rule is then added here (Section 7).

## 6. Format

One CSV per annotator, `annotation/citations/gold_<name>.csv`, UTF-8, one row per
distinct provision and part:

```
id,part,citation,note
<id>,summary,CC:483,
<id>,passage,CPC:615/1/d,
<id>,passage,?:640,act not named in the passage
<id>,summary,NONE,
```

- `part` is `summary` or `passage`.
- A part without any provision gets one row `NONE`, so that we can tell
  "annotated, nothing found" from "not annotated".
- `note` is optional (hard cases, doubts).
- No text of the ruling goes into the file, only ids and canonical forms
  (dgsi.pt terms; personal data).

## 7. Procedure

1. **Pilot**: both annotators annotate the five pilot rulings (`order` p1 to
   p5, from the development set) alone, then compare and update these
   guidelines. Pilot rows are not part of the gold standard.
2. **Main round**: the 100 rulings of `annotation/citations/jtrp_sample.csv`, in the
   order given. The 20 with `set = double` are annotated by both annotators
   alone, without talking about them; the rest by one annotator.
3. **Agreement and adjudication**: Cohen's kappa on the double set; each
   disagreement is discussed and its resolution recorded, not silently fixed.
4. Whoever develops the extractor does not annotate, or annotates only after
   the extractor is frozen, so that it is not tuned to the gold standard.

### Changes to these guidelines

| Date | Change | Reason |
|---|---|---|
| 2026-11-17 | Section 5, rule 3: ranges of numbers and letters are written out like ranges of articles ("art. 71.º, n.º 2, als. a) a f), do CP" → `CP:71/2/a` … `CP:71/2/f`). | Pilot p5: one annotator wrote the range out, the other only `CP:71/2`; all 7 disagreements of the pilot. |
| 2026-11-17 | Section 2: a letter cited without a number ("art. 8.º, als. a) e b)") → the article only (`DL446/1985:8`), with a `note`. | Pilot p1: both annotators did so, but no rule said it; the canonical form has no place for a letter without a number. |
| 2026-11-17 | Section 2: the number of an act keeps its letter ("Portaria n.º 350-A/2025" → `P350-A/2025:17`). | Double set: both annotators wrote it so; `scripts/annotation/agreement.py` rejected the form and now accepts it. |
| 2026-11-17 | Section 1: every distinct canonical form cited in a part is a row ("art. 57.º" and "art. 57.º, n.º 1" → `LAD:57`, `LAD:57/1`). | Double set 006, 012: one annotator also wrote the bare article, the other did not (3 of 7 scored disagreements, fine level only). |
| 2026-11-17 | Section 5, rule 7: a typo is a misspelt form only; an act that seems wrong is written as cited ("art. 344.º, n.º 2 do CPC" → `CPC:344/2`), with a `note`. | Double set 009: one annotator corrected the act to `CC`; correcting needs legal judgement that the extractor cannot have. |
| 2026-11-18 | Section 2, codes table: added `CCP`, `LAD`, `LCS`, `EAJ`, `RDSP`, `CEPMPL` and `LOSJ`. | Pilot and double set: acts not in the table, coded by both annotators with the rule for new acts (abbreviation or initials).|
| 2026-11-18 | Section 5, rule 6: an article with no act takes the act named last before it in the same part (was: only an act named in the same paragraph); the text overrides it when it makes clear the article is from another act. | Single set (criminal rulings): the code is named once and its articles are then cited bare for pages; the old rule made them `?:`, unscored, and an extractor that resolved them would count as wrong. Rows of the pilot and double set written under the old rule are re-adjudicated. |
| 2026-11-19 | Section 5, rule 6: when the act named last is clearly implausible for the article, `?:<article>` with a `note` (which act the rule gives and why it was not used). | Single set: "art. 374.º, n.º 1" after "Portaria n.º 212/2022" in a paragraph on documentary evidence; the rule gave the Portaria, and only legal knowledge points to the Código Civil, named after it. |
| 2026-11-19 | Section 5, rule 10 (new): "e seguintes", "e segs.", "ss" → the first article only, with a `note`. | Single set: "arts. 120.º e segs. do CIRE"; the end of the articles is not in the text, and writing a range would need legal knowledge. |
| 2026-11-19 | Section 2, codes table: added `LDC`. | Single set: "n.º 1 do artigo 2º do Lei da Defesa do Consumidor", cited by its full name only; coded by its initials (rule for new acts). |
| 2026-11-19 | Section 2, codes table: added `LAV` and `CPPT`. | Single set: "artigo 30.º, n.º 2 da LAV" and an article of the CPPT, both cited by their abbreviation. |
| 2026-11-19 | Section 2, codes table: added `CRPREDIAL`. | Single set: cited as "CRPredial"; the code was only an example in the rule for new acts, and `CRP` is the Constitution. |
| 2026-11-19 | Section 2, codes table: added `LAT`. | Single set: act not in the table, coded by its abbreviation (rule for new acts). |
| 2026-11-19 | Section 2, codes table: `LDC` also for "Lei n.º 24/96" (as `LAT` for Lei n.º 98/2009). | Single set: the same ruling cites the act by name and by number; one act, one code. |
| 2026-11-19 | Section 2, codes table: added `EMJ`. | Single set: "artigos 4.º e 7.º, do EMJ", cited by its abbreviation only; coded as cited (rule for new acts). |
| 2026-11-19 | Section 2, codes table: added `LPCJP` and `NRFGS`; `CEP` as a variant of `CEPMPL`. | Single set: "art. 70º, LPCJP"; "Novo Regime do Fundo de Garantia Salarial", cited by name with the DL number; "artigo 138º do CEP" and "do CEPMPL" in the same ruling. |
| 2026-11-19 | Section 4, rule 1: *artigos matriciais* and other numbers of the case file are not law. | Single set: "inscrito na matriz sob o artigo ...88"; one annotator asked. |
| 2026-11-19 | Section 4, rule 4: paragraph sign (§) is a number; an act cited by number only is written with it; an act named without an article gives no row. | Single set: "artigo 6.º, §1º, da CEDH"; "o Regulamento (UE) n.º 1215/2012 é diretamente aplicável". |
| 2026-11-19 | Section 4, rules 6 to 8 (new): a number without an article; texts that are not legislation (collective agreements); an act only named. | Single set: "o n.º 4 …"; "cláusula 15.ª do contrato coletivo …"; "o DL n.º 257/95" without article. |
| 2026-11-19 | Section 5, rule 3: ranges of numbers are written out like ranges of articles and letters. | Single set: "art. 34.º, n.ºs 1 a 3, da Lei n.º 34/2004"; rows had 34/2 and 34/3 only. |
| 2026-11-19 | Section 5, rule 5: an act named only inside a quotation of another act is not "the act named last". | Single set: "do mesmo diploma" after quotations of the NRFGS, with the CIRE named inside one of them. |
| 2026-11-19 | Section 5, rules 11 to 13 (new): numbers and letters in a list; one act, one code; revoked codes other than the old CPC. | Single set: "arts. 131.º e 132.º, n.ºs 1 e 2, als. c) e d), do CP"; `L98/2009` and `LAT` for one act; "art. 2279º do Código Civil de Seabra". |
