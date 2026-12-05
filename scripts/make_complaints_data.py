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
rows = []
for i in range(1500):
    prod = rng.choice(list(P))
    d = P[prod]
    issue = rng.choice(d["issue"])
    details = rng.choice(d["detail"], size=rng.integers(1, 3), replace=False)
    det = ". ".join((lambda t: t[0].upper() + t[1:])(x.format(amt=int(rng.integers(20, 2000)), day=rng.choice(days), num=int(rng.integers(1000, 9999)))) for x in details)
    op = rng.choice(openers)
    issue = issue if op.endswith(", ") else issue[0].upper() + issue[1:]
    text = f"{op}{issue}. {det}. {rng.choice(closers)}".strip()
    rows.append((f"CMP{i + 1:05d}", text, prod))
df = pd.DataFrame(rows, columns=["complaint_id", "text", "product"])
df.to_csv("bank_complaints.csv", index=False)
print(df.shape); print(df["product"].value_counts()); print(df.text.iloc[0])
