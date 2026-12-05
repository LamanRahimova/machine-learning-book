# Chapter 4: solutions to exercises 4.2-4.4 (Machine Learning, Laman Rahimova)
# Run ch04_intro.py first in the same session, or run this whole file.

# %% ex_setup
exec(open("code/ch04_intro.py", encoding="utf-8").read())

# %% ex42
for size in [0.25, 0.40]:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=size,
                                              random_state=4)
    m = LinearRegression().fit(X_tr, y_tr)
    mae = mean_absolute_error(y_te, m.predict(X_te))
    print(f"test_size={size:.2f}  train rows={len(X_tr)}  "
          f"coef={m.coef_[0]:.2f}  test MAE={mae:.2f}")

# %% ex43
for k in [2, 3, 4]:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(customers)
    print(f"k={k}  cluster sizes={np.bincount(km.labels_)}  "
          f"inertia={km.inertia_:,.0f}")

# %% ex44
def run_agent(epsilon, days=5000, seed=1):
    rng = np.random.default_rng(seed)
    est, cnt = np.ones(3), np.zeros(3)
    clicks = 0
    for _ in range(days):
        ch = rng.integers(3) if rng.random() < epsilon else int(np.argmax(est))
        r = rng.random() < true_click_rate[ch]
        clicks += r
        cnt[ch] += 1
        est[ch] += (r - est[ch]) / cnt[ch]
    return cnt.astype(int), est.round(3), clicks

for eps in [0.0, 0.1, 0.3]:
    cnt, est, clicks = run_agent(eps)
    print(f"epsilon={eps:.1f}  days={cnt}  total clicks={clicks}")
