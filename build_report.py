import base64, json, pathlib
FIG="/Users/sujayj/Desktop/ML_Final_Project/figures"
m=json.load(open("/Users/sujayj/Desktop/ML_Final_Project/results.json"))
R=m["results"]
def b64(p): return "data:image/png;base64,"+base64.b64encode(pathlib.Path(p).read_bytes()).decode()
def img(f,cap,w=92):
    return f'<figure><img src="{b64(FIG+"/"+f)}" style="width:{w}%"><figcaption>{cap}</figcaption></figure>'
def pct(x): return f"{x*100:.1f}\\%".replace("\\","")
def f3(x): return f"{x:.3f}"

rows=""
order=["Logistic Regression","Random Forest","Gradient Boosting"]
for name in order:
    r=R[name]; b = (name==m["best_model"])
    cells=f"<td>{f3(r['accuracy'])}</td><td>{f3(r['precision'])}</td><td>{f3(r['recall'])}</td><td>{f3(r['f1'])}</td><td>{f3(r['roc_auc'])}</td><td>{r['train_time_s']}s</td>"
    rows+=f"<tr class='{'best' if b else ''}'><td style='text-align:left'>{name}{' ★' if b else ''}</td>{cells}</tr>"

GITHUB="https://github.com/Sujayj21/adult-income-ml"
topf=", ".join(m["top_features"][:6])
cr=m["classification_report_best"][">50K"]

HTML=f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page{{margin:0.8in}}
body{{font-family:'Times New Roman',Georgia,serif;color:#111;font-size:11pt;line-height:1.5;}}
h1.title{{font-size:18pt;text-align:center;margin:0 0 4px;line-height:1.25;}}
.authors{{text-align:center;font-size:11pt;margin:10px 0 2px;}}
.aff{{text-align:center;font-size:10pt;color:#333;margin-bottom:2px;}}
h2{{font-size:13pt;border-bottom:1px solid #999;padding-bottom:2px;margin:18px 0 6px;}}
h3{{font-size:11.5pt;margin:12px 0 3px;}}
p{{margin:6px 0;text-align:justify;}}
figure{{text-align:center;margin:10px 0;}}
figcaption{{font-size:9pt;color:#444;margin-top:3px;}}
table{{border-collapse:collapse;margin:8px auto;font-size:10pt;width:98%;}}
th,td{{border:1px solid #bbb;padding:4px 7px;text-align:center;}}
th{{background:#eee;}}
tr.best{{background:#eaf5ea;font-weight:bold;}}
code{{font-family:Menlo,Consolas,monospace;font-size:9.5pt;background:#f0f0f0;padding:0 2px;}}
.cover{{height:8.3in;display:flex;flex-direction:column;justify-content:center;text-align:center;page-break-after:always;}}
.ref{{font-size:9.5pt;margin:5px 0;padding-left:22px;text-indent:-22px;}}
a{{color:#0a52a8;text-decoration:none;}}
</style></head><body>

<div class="cover">
  <div style="font-size:12pt;color:#555;letter-spacing:2px;">FINAL PROJECT REPORT</div>
  <h1 class="title" style="font-size:22pt;margin-top:18px;">Predicting Income Level from U.S. Census Data:<br>A Comparative Study of Three Machine Learning Models</h1>
  <div style="margin-top:28px;font-size:14pt;">Sujay Jayakumar</div>
  <div class="aff" style="font-size:11pt;">College of Computing and Informatics<br>University of North Carolina at Charlotte</div>
  <div style="margin-top:24px;font-size:10.5pt;color:#555;">Fall 2026</div>
</div>

<h2>1&nbsp;&nbsp;Introduction</h2>
<p>Predicting a person's income bracket from demographic and employment attributes is a classic
socioeconomic problem with applications in policy analysis, credit scoring, and targeted social
programs. In this project I build a complete supervised machine-learning pipeline to predict whether
an individual earns more than \$50,000 per year using the <b>Adult Census Income</b> dataset, which
contains <b>{m['n_samples']:,} records</b> described by <b>{m['n_features']} features</b> drawn from
the 1994 U.S. Census. The task is a binary classification problem, and the dataset comfortably exceeds
the project requirement of at least 10,000 samples and five features.</p>
<p>My goals were threefold: (i) perform a thorough exploratory analysis to understand the data and its
challenges, (ii) design a reproducible preprocessing pipeline that correctly handles mixed numeric and
categorical features with missing values, and (iii) train and rigorously compare <b>three</b> machine
learning algorithms — Logistic Regression, Random Forest, and Gradient Boosting — to identify the best
model and understand <i>why</i> it performs best. All source code is publicly available on GitHub:
<a href="{GITHUB}">{GITHUB}</a>.</p>

<h2>2&nbsp;&nbsp;Data</h2>
<h3>2.1&nbsp;&nbsp;Introducing the data</h3>
<p>The Adult dataset (Becker and Kohavi) consists of {m['n_samples']:,} rows and {m['n_features']}
predictor columns, split into {len(m['num_features'])} numeric features
(<code>{', '.join(m['num_features'])}</code>) and {len(m['cat_features'])} categorical features
(<code>{', '.join(m['cat_features'])}</code>). The prediction target is the binary label
<code>income &gt; 50K</code>. The classes are <b>imbalanced</b>: only {pct(m['positive_rate'])} of
individuals earn more than \$50K (Figure 1), which makes accuracy alone an insufficient metric and
motivates the use of precision, recall, F1, and ROC-AUC.</p>
{img("fig1_class_balance.png","Figure 1: Class balance. The positive class (&gt;50K) is the minority at "+pct(m['positive_rate'])+".",54)}

<h3>2.2&nbsp;&nbsp;Basic (visual) analysis</h3>
<p>Figure 2 shows the distributions of the numeric features. Several are strongly right-skewed —
notably <code>capital-gain</code> and <code>capital-loss</code>, which are zero for most people, and
<code>fnlwgt</code> (the census sampling weight). <code>age</code> and <code>hours-per-week</code> are
more bell-shaped. Figure 3 shows that the numeric features are only weakly correlated with one another
(the strongest relationship is the mild link between <code>education-num</code> and the others),
indicating limited redundancy. Figure 4 examines the single most predictive categorical relationship:
the probability of earning &gt;50K rises sharply with education, from near zero for those with only a
preschool/elementary education to well over 70\% for those holding professional or doctoral degrees.</p>
{img("fig2_numeric_dists.png","Figure 2: Distributions of the six numeric features. capital-gain/loss and fnlwgt are heavily skewed.")}
{img("fig3_corr.png","Figure 3: Pearson correlations among numeric features — generally weak, so little redundancy.",60)}
{img("fig4_income_by_education.png","Figure 4: Share of individuals earning &gt;50K by education level — a strong, monotonic signal.",82)}

<h3>2.3&nbsp;&nbsp;Preprocessing</h3>
<p>Missing values (encoded as <code>?</code> in <code>workclass</code>, <code>occupation</code>, and
<code>native-country</code>) were replaced with <code>NaN</code>. I then built a single
<code>ColumnTransformer</code> so that preprocessing is learned <i>only</i> on the training data and
applied identically to the test data, preventing leakage. Numeric features are imputed with the median
and standardized to zero mean and unit variance; categorical features are imputed with the most
frequent value and one-hot encoded (with <code>handle_unknown='ignore'</code> so unseen categories at
test time do not break inference). The data was split <b>80/20</b> into train and test sets with
<b>stratification</b> on the label to preserve the class ratio.</p>

<h2>3&nbsp;&nbsp;Methods</h2>
<p>I selected three models of increasing capacity so that the comparison spans a simple linear baseline,
a bagging ensemble, and a boosting ensemble.</p>
<h3>3.1&nbsp;&nbsp;Logistic Regression</h3>
<p>Logistic Regression is a linear model that estimates the log-odds of the positive class as a weighted
sum of the (standardized, one-hot-encoded) features. It is fast, interpretable, and serves as a strong
baseline; it assumes a roughly linear decision boundary in feature space. I used L2 regularization and
up to 2,000 iterations to ensure convergence.</p>
<h3>3.2&nbsp;&nbsp;Random Forest</h3>
<p>A Random Forest (Breiman) is an ensemble of decision trees trained on bootstrap samples with random
feature subsets at each split; predictions are averaged. It captures non-linear interactions and is
robust to feature scaling and outliers. I used 300 trees. Random Forests also yield a natural measure
of feature importance, which I use for interpretation.</p>
<h3>3.3&nbsp;&nbsp;Gradient Boosting</h3>
<p>Gradient Boosting (Friedman) builds trees sequentially, with each new tree correcting the residual
errors of the current ensemble. I used scikit-learn's histogram-based implementation
(<code>HistGradientBoostingClassifier</code>, 400 boosting iterations, learning rate 0.08), which bins
features for speed and typically achieves state-of-the-art accuracy on tabular data such as this.</p>

<h2>4&nbsp;&nbsp;Results</h2>
<h3>4.1&nbsp;&nbsp;Experimental setup</h3>
<p>Each model was wrapped in the same preprocessing pipeline, trained on the training split, and
evaluated on the untouched 20\% test set. I report accuracy, precision, recall, F1 (all for the
positive &gt;50K class), and ROC-AUC, together with training time. A fixed random seed (42) makes every
result reproducible.</p>

<h3>4.2&nbsp;&nbsp;Model comparison</h3>
<table>
<tr><th style="text-align:left">Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Train time</th></tr>
{rows}
</table>
<p style="text-align:center;font-size:9pt;color:#555;">Table 1: Test-set performance of the three models (★ = best). Metrics are for the positive class.</p>

{img("fig5_roc.png","Figure 5: ROC curves. Gradient Boosting dominates across all thresholds (AUC = "+f3(R['Gradient Boosting']['roc_auc'])+").",58)}

<h3>4.3&nbsp;&nbsp;Observation and analysis</h3>
<p><b>Gradient Boosting is the clear winner</b>, achieving {pct(R['Gradient Boosting']['accuracy'])}
accuracy and an ROC-AUC of {f3(R['Gradient Boosting']['roc_auc'])}, versus
{f3(R['Random Forest']['roc_auc'])} for Random Forest and {f3(R['Logistic Regression']['roc_auc'])}
for Logistic Regression. This ordering is exactly what theory predicts: the linear model underfits the
non-linear interactions among features (e.g., marital status × hours-per-week × capital-gain), the
Random Forest captures them through bagging, and Gradient Boosting captures them most effectively by
sequentially correcting its own errors. The gains over the baseline are meaningful — roughly
{(R['Gradient Boosting']['f1']-R['Logistic Regression']['f1'])*100:.1f} F1 points — while training still
completes in a few seconds.</p>
<p>Figure 6 shows the confusion matrix for the best model. Consistent with the class imbalance, the
model is better at identifying the majority <code>&lt;=50K</code> class; for the minority
<code>&gt;50K</code> class it reaches precision {cr['precision']:.2f} and recall {cr['recall']:.2f},
meaning it is fairly conservative — when it predicts high income it is usually right, but it still
misses some genuinely high earners. Figure 7 reports the aggregated Random Forest feature importances:
the dominant predictors are <code>{topf}</code>, which aligns with intuition (marital status, age,
capital gains, education, and hours worked are the economic signals one would expect) and with the EDA
in Section 2.</p>
{img("fig6_confusion.png","Figure 6: Confusion matrix for Gradient Boosting on the test set.",50)}
{img("fig7_importance.png","Figure 7: Aggregated feature importance from the Random Forest (one-hot columns summed per original feature).",72)}

<h2>5&nbsp;&nbsp;Conclusions</h2>
<p>I built a complete, leakage-free machine-learning pipeline for income prediction and compared three
algorithms on nearly 49,000 census records. Gradient Boosting performed best
(AUC&nbsp;=&nbsp;{f3(R['Gradient Boosting']['roc_auc'])}, accuracy&nbsp;=&nbsp;{pct(R['Gradient Boosting']['accuracy'])}),
followed by Random Forest and then the Logistic Regression baseline — confirming that boosted tree
ensembles are especially well suited to heterogeneous tabular data. The analysis also surfaced the key
economic drivers of high income and the challenge posed by class imbalance.</p>
<p><b>What I learned.</b> This project taught me how to assemble numeric and categorical preprocessing
into one reproducible <code>ColumnTransformer</code>/<code>Pipeline</code>, why metrics beyond accuracy
matter for imbalanced data, and how model capacity trades off against interpretability and training
cost. <b>Future improvements</b> would include hyper-parameter tuning via cross-validated grid/Bayesian
search, addressing imbalance with class weights or threshold tuning (to raise recall on the minority
class), adding calibrated probabilities, and trying a stacked ensemble or XGBoost/LightGBM.</p>

<h2>6&nbsp;&nbsp;References</h2>
<p class="ref">Becker, Barry, and Ronny Kohavi. "Adult." <i>UCI Machine Learning Repository</i>, 1996, https://doi.org/10.24432/C5XW20.</p>
<p class="ref">Breiman, Leo. "Random Forests." <i>Machine Learning</i>, vol. 45, no. 1, 2001, pp. 5–32.</p>
<p class="ref">Friedman, Jerome H. "Greedy Function Approximation: A Gradient Boosting Machine." <i>The Annals of Statistics</i>, vol. 29, no. 5, 2001, pp. 1189–1232.</p>
<p class="ref">Pedregosa, Fabian, et al. "Scikit-learn: Machine Learning in Python." <i>Journal of Machine Learning Research</i>, vol. 12, 2011, pp. 2825–2830.</p>
<p class="ref">Kohavi, Ron. "Scaling Up the Accuracy of Naive-Bayes Classifiers: A Decision-Tree Hybrid." <i>Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD)</i>, AAAI Press, 1996, pp. 202–207.</p>

<h2>7&nbsp;&nbsp;Acknowledgement</h2>
<p>This project uses the publicly available Adult Census Income dataset (Becker and Kohavi) accessed
through OpenML, and the open-source scikit-learn, pandas, NumPy, Matplotlib, and Seaborn libraries.
In the spirit of the course's AI-use policy, I disclose that I used an AI assistant
(Claude, by Anthropic) to help scaffold the scikit-learn pipeline code and to help draft and edit the
prose of this report. I selected the dataset and problem, directed the modeling choices, and
<b>ran and verified every experiment myself</b>; all reported numbers and figures are the genuine
output of the code in the linked repository.</p>

<h2>8&nbsp;&nbsp;Source Code</h2>
<p>The complete, publicly accessible source code (pipeline, figures, and this analysis) is available at:
<br><a href="{GITHUB}">{GITHUB}</a></p>

</body></html>"""
pathlib.Path("/Users/sujayj/Desktop/ML_Final_Project/ML_Final_Project_Report.html").write_text(HTML)
print("report html written")
