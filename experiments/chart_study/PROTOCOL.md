# Protocol: independent judgement of the charts chosen by GraphLens

Said Fathalla and Heba Mohamed, Faculty of Science, Alexandria University.
The design was fixed on 16 December 2026, before any answers were collected. This document (version 1.4, 21 December 2026) describes the study and gives the results and how each is obtained.

## 1. Objective

To test whether analysts who were not involved in the work judge the charts chosen by the GraphLens decision tree to be more suitable than those chosen by fixed defaults, on analytical tasks written for this study. All tests are two-sided, and the result is reported whichever way it falls.

## 2. Study design

Sixteen analytical tasks are written, and each method chooses a chart for every task. Tasks on which both methods choose the same chart give raters nothing to compare, so they are counted (agreement between the methods) but not rated. Only the tasks on which the methods differ go into the questionnaire: 6 of the 16 (Section 4).

The rating is a blinded, within-subject paired comparison:

- Each rater judges both charts of every task, without knowing which method produced which.
- For each rater and task, the two charts are assigned to positions A and B at random.
- The task order is fixed: E1, E3, E7, D1, D5, D7.

## 3. Participants

- **Who:** people with experience in data analysis or in making charts. People involved in the GraphLens work are excluded.
- **How many:** 8 to 15 raters were planned; 10 were invited and 10 returned their answers.
- **Recruitment:** personal invitation by e-mail.
- **Compensation:** none.

## 4. Materials

**Tasks.** Sixteen analytical questions were written before either method was applied to them: eight on EVENTSKG release 3.0 and eight on the released snapshot of the DBpedia film sample (1,855 films). Each question comes with a table that answers it.

**Methods compared.**
- *GraphLens:* `LayoutClassifier.rank` applied to `describe_view` of the task's table. The first chart type in the ranking that can be drawn is used.
- *Fixed defaults:* rules in the style of Show Me (Mackinlay et al., 2007): a line chart for a time column, a map for a location, a scatter plot for two or more numeric columns, and a bar chart otherwise.

**Selection of tasks.** The table lists the 16 tasks and the chart each method chooses (E: EVENTSKG, D: DBpedia). The methods agree on 10 tasks, and this share is reported (`tasks.csv`). The 6 tasks on which they differ are rated. On all of them, GraphLens chooses a box or violin plot and the defaults a bar chart of the mean per category.

| Task | Question | GraphLens | Defaults | Rated |
|---|---|---|---|---|
| E1 | How do submission numbers differ between research fields? | Violin | Bar | yes |
| E2 | How has the typical acceptance rate changed over the years? | Line | Line | no |
| E3 | How are acceptance rates distributed in each decade? | Box plot | Bar | yes |
| E4 | Which host countries have the highest typical acceptance rate? | Map | Map | no |
| E5 | How does the number of accepted papers relate to the number of submissions? | Scatter | Scatter | no |
| E6 | Which 15 series have held the most editions? | Bar | Bar | no |
| E7 | How do the acceptance rates of the 10 largest series compare? | Box plot | Bar | yes |
| E8 | How has the average number of submissions per edition developed in each research field? | Line | Line | no |
| D1 | How do production budgets differ between the 10 most frequent original languages? | Violin | Bar | yes |
| D2 | How has the typical production budget changed over the release years? | Line | Line | no |
| D3 | Which production countries have the highest typical recovery rate? | Map | Map | no |
| D4 | How does the recouped amount relate to the production budget? | Scatter | Scatter | no |
| D5 | How are recovery rates distributed in each decade? | Box plot | Bar | yes |
| D6 | Which 15 original languages have the highest typical budget? | Bar | Bar | no |
| D7 | How do recovery rates compare between the 10 most frequent production countries? | Box plot | Bar | yes |
| D8 | How has the share of films that recover their budget changed over the release years? | Line | Line | no |

**Charts.** Both charts of a pair are drawn with GraphLens's renderers and settings, at the same size and without a title. Category order, colours, orientation and number format are matched, so only the chart type differs.

**Questionnaire.** A single HTML page that works offline, with all charts embedded (`chart-study-questionnaire.html`).
- Each task opens with a short plain-language explanation of its terms.
- The source knowledge graphs are not named.
- The chart codes in the page do not reveal the method. The key (`chart_key.csv`) is not given to raters.

## 5. Procedure

1. The rater reads the introduction, gives consent and states their role and years of experience.
2. For each task, the rater:
   - rates chart A and chart B from 1 (not suitable) to 5 (very suitable) for answering the question;
   - chooses the chart they would use (A, B or no preference);
   - may add a comment.
3. The rater saves the answers to a file, `chart-study-answers-<id>.json`, and returns it by e-mail.

The study takes about 10 minutes.

## 6. Outcome measures

- **Primary:** the suitability rating of each chart (1 to 5).
- **Secondary:** preference for the tree chart, the default chart or neither.
- **Descriptive:** per-task ratings and choices, comments, and the raters' background.

## 7. Statistical analysis

1. **Main test.** For each rater, the mean rating of the tree charts and of the default charts over the six tasks, compared with a Wilcoxon signed-rank test. Reported with:
   - the median rater difference;
   - the number of raters who rated the tree charts higher, lower or equal;
   - the matched-pairs rank-biserial correlation.

   With fewer than 6 raters, this test cannot reach p < 0.05.
2. **Preference.** A binomial test (p = 0.5) on all choices between the two charts, leaving out "no preference". Because one rater's choices are not independent, a sign test at rater level is also run.
3. **Per task.** Median and mean ratings and choice counts, descriptive only, with no test per task.
4. **Background.** The raters' roles and years of experience are reported.
5. **Inclusion.**
   - A file is analysed only if all six tasks are answered.
   - Each rater contributes one file.
6. **Comments** are reported verbatim and are not coded.

## 8. Results and how they are obtained

`results.xlsx` holds the analysis. Its *Ratings* sheet lists all 60 judgements, decoded from the answer files with `chart_key.csv`: one row per rater and task, with the rating of the GraphLens chart, the rating of the bar chart and the chart chosen. The *Raters* and *Tasks* sheets average and count these rows, and the *Results* sheet computes every value below with spreadsheet formulas. All ten files were complete, and each rater contributed one file.

| Result | How it is obtained | Value |
|---|---|---|
| Choices | Count the rows where the chosen chart is GraphLens | 48 of 60 (80%) |
| Preference test | Two-sided binomial test, p = 0.5: `=2*BINOMDIST(12,60,0.5,TRUE)` | p < 0.001 |
| Raters choosing | Count the raters who chose GraphLens in more than 3 of their 6 decisions | 9 of 10 (1 mostly chose the bar) |
| Sign test | 9 raters against 1: `=2*BINOMDIST(1,10,0.5,TRUE)` | p = 0.021 |
| Raters rating | For each rater, average the two ratings over their six rows and compare | 9 of 10 rate GraphLens higher |
| Mean ratings | Average of each rating column | 4.0 and 2.5 |
| Main test | Two-sided Wilcoxon signed-rank test on the ten pairs of rater averages (median difference +1.75); the only negative difference has rank 9 of 10, so W = 9. The workbook uses the normal approximation (p = 0.059); the exact distribution gives p = 0.061 | p = 0.06 |
| Effect size | Rank-biserial correlation, (46 − 9) / 55 | r = 0.67 |
| Tasks | For each task, count the GraphLens and bar choices | GraphLens has more on all six (E1 9–1, E3 8–2, E7 9–1, D1 9–1, D5 6–4, D7 7–3) |
| Background | From the answer files | 6 researchers, 3 data analysts in industry, 1 other; 4 with more than 10 years of experience, 4 with 6 to 10, 1 with 2 to 5, 1 with less than 2 |

**Comments.** One rater commented on two tasks: "I don't understand chart B. I think the x axis is reversed" (D5) and "the same here, I believe Chart A is reversed" (D7).

## 9. Reporting

One paragraph in Section 6.2 of the paper: the share of tasks on which the methods agree (10 of 16), the preference result with the binomial and sign tests, and the ratings with the Wilcoxon test and its effect size.

## 10. Ethics and data availability

- **Consent:** participation is voluntary and anonymous. Raters consent to the use of their anonymous answers in a research publication.
- **Anonymity:** no name or e-mail address is recorded, and each file carries a random rater ID.
- **Released materials:** the questionnaire, tasks, key, protocol, anonymised answers and the results workbook are published in this folder of the GraphLens repository (`experiments/chart_study/`).
