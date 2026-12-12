# Demo Video Script (about 7 minutes)

Narrated walkthrough for the demo-video component: about two and a half minutes of slides, then
four and a half minutes in the app. Every number below comes from the pipeline outputs
(`reports/test_results.json`, `reports/tables/`, `tools/build_deliverables/whatif.json`). Record at
1080p. Adjust timings to the length your lecturer requires.

**Before recording**

1. `streamlit run app/streamlit_app.py` and open <http://localhost:8501> (or use the deployed app);
   score one customer once so the model is cached.
2. Close notifications; zoom the browser to 110–125% so text is readable in the video.
3. Decide who speaks each part (suggested split for five speakers below).

---

## 0:00 – 0:30 · Problem (Speaker 1, slides 1–2)

> "Hi, we are Group [X]. Our client is the retention team of a telecom company. Last quarter
> 1,869 of 7,043 customers left, that is 26.5%. The team cannot call
> everyone, so our question is: **who should they call first?**"

## 0:30 – 1:10 · Data and approach (Speaker 2, slides 3–4)

> "We used the IBM Telco Customer Churn sample data and followed the KDD process. We removed
> identifiers, location fields and four columns that leak the answer, such as the churn score.
> We also left out the monthly bill, because it is just the sum of the service prices, and gender
> and senior status, which added nothing measurable. That leaves 16 attributes. In the data,
> month-to-month customers and customers in their first months churn the most."

## 1:10 – 1:50 · How we judge and select models (Speaker 3, slides 5–7)

> "Accuracy would fool us: a model that says nobody leaves is 73% accurate. So we used
> the team's own rule: call from the top of the risk list while at least 7 in 10 calls reach a
> real churner, and catch as many churners as possible. That is **recall at 70% precision**.
> We froze this metric, a 2-point margin and the selection rule before tuning.
> Out of 17 variants, the best was **Logistic Regression on the original data**, catching 52% of churners
> in cross-validation. The best complex model, Random Forest on the original data, reached 51%.
> So the simplest model to explain was also the best in this comparison, and the rule chose it directly.
> A stricter check, nested cross-validation, put XGBoost about 2 points ahead,
> well within the spread between folds. So our model is a defensible choice, not a clear winner."

## 1:50 – 2:30 · Results on unseen customers (Speaker 4, slides 8–9)

> "On 1,409 customers the model had never seen, it flagged 280 as high risk.
> 189 of them really left, 68% precision, and they are
> 51% of all churners. If the team can only make a fixed number of calls, the
> riskiest 20% of customers contain 51% of all churners,
> 2.5 times better than a random list. Ranking quality was a bit lower than in cross-validation: ROC-AUC 0.849, just under the
> 0.859 target we set, though within the uncertainty of a test set this size."

## 2:30 – 6:30 · Live demo (Speaker 5, slide 12, then the browser)

1. **Score one customer.** Choose *Profile A – new fibre customer*.
   > "This customer is three months in, month-to-month, on fibre, paying by electronic check.
   > The model gives a 75% churn probability, High risk. The chart under
   > 'Why this score?' shows the reasons: orange bars push the risk up, blue bars pull it down.
   > The model mainly looks at tenure, the services a customer has and whether they have a partner or dependents. On the left, the suggestions turn these
   > reasons into actions, such as a contract upgrade offer. The probability is calibrated, so a
   > score like this means roughly that share of similar customers really leave."
2. Change **Contract** to *Two year* and **Payment Method** to *Credit card (automatic)*.
   > "If this customer moved to a two-year contract with automatic payment, the risk would drop
   > from 75% to 36%, Medium risk. That tells the team which offer to
   > make." *(Switch the two fields back.)*
3. Switch to *Profile B – loyal DSL customer*.
   > "A five-year customer on a two-year DSL contract gets under 1%, Low risk.
   > Notice there is no gender or age field: the model does not use them. We checked the flags
   > anyway: precision and recall do not differ significantly between men and women, or between seniors and others."
4. **Score a customer list.** Open the tab and click *Load the example list (25 hypothetical customers)*.
   > "The team can also upload a whole list, as a CSV or Excel file. The app checks every column
   > and value, and if something is wrong it names the rows to fix instead of crashing. Customers
   > are sorted by risk, and the High-risk call list can be downloaded with one click."
5. Scroll to **Is calling these customers worth it?**
   > "This value estimate compares whom to call. The probabilities come from the model, but the
   > call cost, the offer cost and how many churners an offer keeps are assumptions the team
   > sets here. With our default assumptions on the test customers, per 1,000 customers, calling
   > the High-risk list is worth about $11,867, High and Medium $13,585,
   > and everyone minus $10,635. These are illustrations, not results: with real costs
   > the best stopping point can change."
6. **About the model.** Briefly show the test metrics with their confidence intervals.
   > "The last tab is for anyone who wants to check our work: which model was selected and why,
   > the test results with their confidence intervals, and the comparison of all 17 variants.
   > The intervals are wide because the test set has only 374 churners, and we show them
   > on purpose."

## 6:30 – 7:00 · Recommendations and limits (Speaker 1, slides 14–15)

> "Our recommendations: start with the High-risk list as the call list, focus offers on new
> month-to-month customers, test every offer with a control group, and retrain when fewer than
> 7 in 10 calls reach a real churner. The limits: this is fictional data from one quarter, and we
> evaluated the same test set twice, before and after a code review. Thank you."

---

**Checklist after recording:** audio clear, app text readable, no personal data on screen, video
uploaded with public (no-login) access and the link pasted into the report appendix and slide 16.
