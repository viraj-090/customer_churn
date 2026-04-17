from src.preprocessing import load_data, preprocess_data,transform, split_data, handle_imbalance
from src.train import train_model, evaluate, save_model

df,y = load_data('data/Bank_customer.csv')
X_train, X_test, y_train, y_test = split_data(df,y)
X_train_pre  = preprocess_data(X_train)
X_train_tr, prepprocessor = transform(X_train_pre)

X_train_sm, y_train_sm = handle_imbalance(X_train_tr, y_train)

model = train_model(X_train_sm, y_train_sm)

X_test_pre = preprocess_data(X_test)
X_test_tr = prepprocessor.transform(X_test_pre)
print(f"-----------------------------------------{X_test_tr.shape}")
evaluate(model, X_test_tr, y_test)

save_model(model,prepprocessor)