"""Synthetic bank customer-complaint texts for Chapter 9 (NLP).
SYNTHETIC DATA: every sentence was written for "Machine Learning" by Laman Rahimova and
combined at random. No real customer or bank is described."""
import numpy as np, pandas as pd
rng = np.random.default_rng(909)
P = {
 "credit_card": {
  "issue": ["I was charged an annual fee that nobody told me about", "my card was declined at the supermarket even though I have credit left",
            "there is a transaction on my statement that I did not make", "the interest rate on my card went up without notice",
            "my credit limit was reduced without any explanation", "I paid my card balance but it still shows as late"],
  "detail": ["the charge was {amt} dollars", "this happened twice last month", "I checked my statement on {day}",
             "the merchant says the payment never arrived", "my card ends in {num}"]},
 "mortgage": {
  "issue": ["my monthly mortgage payment increased by a lot", "the bank lost the documents for my mortgage application",
            "I asked for a payment holiday and got no answer", "the escrow account calculation looks wrong",
            "the early repayment fee is much higher than I was told", "my mortgage rate did not change when the central bank cut rates"],
  "detail": ["the increase is {amt} dollars per month", "I sent the documents on {day}", "the loan officer does not return my calls",
             "the property valuation took two months", "we bought the house three years ago"]},
 "savings_account": {
  "issue": ["the interest on my savings account was not paid this month", "I cannot withdraw money from my deposit account",
            "the bank closed my savings account without telling me", "a fee was taken from my savings balance",
            "the bonus interest rate was removed after one month", "my transfer to the savings account disappeared"],
  "detail": ["the missing amount is {amt} dollars", "I noticed it on {day}", "the branch told me to call the hotline",
             "I have had this account for ten years", "the account number ends in {num}"]},
 "mobile_app": {
  "issue": ["the mobile app crashes every time I log in", "I cannot reset my password in the app",
            "the app shows the wrong balance", "push notifications for payments stopped working",
            "the fingerprint login does not work after the update", "the app logs me out while I make a transfer"],
  "detail": ["I use the latest version of the app", "it started after the update on {day}", "I reinstalled it but nothing changed",
             "my phone is two years old", "the error code is {num}"]},
 "personal_loan": {
  "issue": ["my loan application was rejected without a reason", "the loan payment was taken twice from my account",
            "I want to repay my loan early but the bank refuses", "the loan agreement has a fee I did not agree to",
            "the loan money arrived one week late", "the bank keeps calling me about a loan I already repaid"],
  "detail": ["the loan amount is {amt} dollars", "I applied on {day}", "my credit history is good",
             "I need the money for car repairs", "the reference number is {num}"]},
}
openers = ["", "Hello, ", "Dear bank, ", "Good morning. ", "Hi, "]
closers = ["Please fix this.", "I want a refund.", "This is not acceptable.", "Please call me back.",
           "I am thinking about moving to another bank.", "Thank you for your help.", ""]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "the 3rd", "the 15th", "the 28th"]
# Issues that can happen with any product: they make the task realistic and harder
generic_issues = ["I was charged a fee that I did not expect", "nobody answers the phone at the call centre",
                  "the interest rate is higher than I was promised", "my payment did not arrive on time",
                  "the branch staff could not help me", "I waited for three weeks and got no answer",
                  "the letter from the bank has wrong information", "money was taken from my account twice"]
generic_details = ["I have been a customer for {num} days", "this happened on {day}", "the amount was {amt} dollars",
                   "I called four times", "my friend had the same problem"]
hints = {"credit_card": ["about my card", "on my card statement", "for my credit card"],
         "mortgage": ["about my home loan", "for the house", "on my mortgage account"],
         "savings_account": ["on my deposit", "in my savings", "on my savings account"],
         "mobile_app": ["in the app", "on my phone", "in online banking"],
         "personal_loan": ["about my loan", "for my car loan", "on the loan account"]}
cross = ["I also have a credit card with you.", "My mortgage is with you as well.",
         "I use the mobile app every day.", "I also have a savings account here.", "I also took a loan last year."]
def fill(x):
    x = x.format(amt=int(rng.integers(20, 2000)), day=rng.choice(days), num=int(rng.integers(100, 9999)))
    return x[0].upper() + x[1:]
rows = []
products = list(P)
for i in range(1500):
    prod = rng.choice(products)
    d = P[prod]
    kind = rng.choice(["specific", "mixed", "vague"], p=[0.55, 0.30, 0.15])
    if kind == "specific":
        issue = rng.choice(d["issue"])
        details = [fill(x) for x in rng.choice(d["detail"] + generic_details, size=rng.integers(1, 3), replace=False)]
    elif kind == "mixed":
        issue = rng.choice(generic_issues) + " " + rng.choice(hints[prod])
        details = [fill(rng.choice(d["detail"]))]
    else:
        issue = rng.choice(generic_issues) + " " + rng.choice(hints[prod])
        details = [fill(rng.choice(generic_details))]
    sentences = details + ([rng.choice(cross)] if rng.random() < 0.10 else [])
    op = rng.choice(openers)
    issue = issue if op.endswith(", ") else issue[0].upper() + issue[1:]
    text = f"{op}{issue}. {'. '.join(x.rstrip('.') for x in sentences)}. {rng.choice(closers)}".strip()
    label = prod if rng.random() > 0.03 else rng.choice(products)   # 3% mislabelled, as in real data
    rows.append((f"CMP{i + 1:05d}", text, label))
df = pd.DataFrame(rows, columns=["complaint_id", "text", "product"])
df.to_csv("bank_complaints.csv", index=False)
print(df.shape); print(df["product"].value_counts()); print(df.text.iloc[:3].tolist())
