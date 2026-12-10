# Demo Video Script (about 7 minutes)

Narrated walkthrough for the 20% demo-video component. Every number below comes from the
pipeline outputs (`reports/test_results.json`, `reports/tables/`). Record the screen at 1080p
with the slides on one side and the Streamlit app ready in a browser tab. Adjust timings to the
length your lecturer requires.

**Before recording**

1. `streamlit run app/streamlit_app.py` and open <http://localhost:8501>; wait until the
   first prediction has loaded once (the model is cached after that).
2. Have `app/sample_customers.csv` ready to upload.
3. Close notifications; zoom the browser to 110–125% so text is readable in the video.
4. Decide who speaks each part (suggested split for five speakers below).

---

## 0:00 – 0:40 · Problem (Speaker 1, slides 1–2)

> "Hi, we are Group [X]. Our client is the retention team of a telecom company. Last quarter
> 1,869 of 7,043 customers left, that is 26.5%. The team cannot call
> everyone, so our question is: **who should they call first?** Every call to a customer who would
> have stayed wastes an offer, and every churner we miss is lost revenue."

## 0:40 – 1:30 · Data and approach (Speaker 2, slides 3–4)

> "We used the IBM Telco Customer Churn sample data and followed the KDD process. We removed
> identifiers, location fields and four columns that leak the answer, such as the churn score and
> the churn reason, which leaves 19 attributes. We set aside 20% of customers as a test set that we
> touched only once, at the very end.
> In the data, month-to-month customers and customers in their first months churn the most."

*Show slide 4 (contract and tenure charts).*

## 1:30 – 2:30 · How we judge models (Speaker 3, slide 5)

> "Accuracy would fool us: a model that says nobody leaves is 73% accurate and catches no
> one. So we used the retention team's own rule: call customers from the top of the risk list
> while at least 7 in 10 calls reach a real churner, and catch as many churners as possible.
> That is **recall at 70% precision**. We froze this rule, a noise margin of
> 9.4 points and the selection rule **before** tuning any model."

## 2:30 – 3:30 · Comparison and selection (Speaker 3, slides 6–7)

> "We tuned six models with three ways of handling class imbalance, 17 variants, all on the same
> five folds. The best was Logistic Regression with Original data, catching 53% of churners in
> cross-validation. But plain Logistic Regression was only 0.5 points behind,
> well inside the noise margin. So by our frozen rule this is a tie, and we chose the model that is
> easiest to explain: **Logistic Regression with Original data**."

## 3:30 – 4:30 · Results on unseen customers (Speaker 4, slides 8–9)

> "On 1,409 customers the model had never seen, it flagged 281 as high risk.
> 188 of them really left, which is 67% precision, and they are
> 50% of all churners. If the team can only call a fixed number of people, the
> riskiest 20% of customers contain 51% of all churners,
> 2.5 times better than a random list."

## 4:30 – 6:15 · Live demo (Speaker 5, slide 12 → browser)

1. **Score one customer.** Choose example *Profile A – new fibre customer*.
   > "This customer is three months in, month-to-month, fibre, paying by electronic check. The
   > model gives a 61% churn probability, High risk. The chart shows why: the
   > orange bars push risk up. The suggestions turn these reasons into actions, such as a contract
   > upgrade offer."
2. Change **Contract** to *Two year* and **Payment Method** to *Credit card (automatic)*.
   > "If this customer moved to a two-year contract on automatic payment, the risk would drop from
   > 61% to 22%, Low risk." *(Then switch the two fields back.)*
3. Switch to *Profile B – loyal DSL customer*.
   > "A five-year customer on a two-year DSL contract gets under 1%, Low risk."
4. **Score a customer list.** Upload `app/sample_customers.csv`.
   > "The team can also upload a whole list. Customers are sorted by risk and the call list can
   > be downloaded. Below it, the value estimate compares whom to call. The cost, the share of
   > churners an offer keeps and the extra months are our assumptions, set with these inputs; the
   > probabilities come from the calibrated model."
5. **About the model.** Briefly show the metrics with confidence intervals.

## 6:15 – 7:00 · Drivers, recommendations, limits (Speaker 1, slides 10, 14–15)

> "SHAP shows the model relies most on tenure, the services a customer has, the contract type and whether they have a partner or dependents. Related attributes, like the monthly bill and
> the services it pays for, are shown together because the model cannot separate them. Our recommendations: use the High-risk
> list as the call list, focus offers on new month-to-month customers, test every offer with a
> control group, and retrain the model regularly. The limits: this is fictional sample data from one
> quarter, so the model classifies a snapshot rather than forecasting the future. Thank you."

---

**Checklist after recording:** audio clear, app text readable, no personal data on screen, video
uploaded with public (no-login) access and the link pasted into the report appendix and slide 16.
