from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import instaloader

app = Flask(__name__)

# Load Model and Label Encoders
def load_model():
    model = joblib.load('fake_account_classifier.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    return model, label_encoders

# Predict Fake Account
def predict_fake_account(input_data, model, label_encoders):
    input_df = pd.DataFrame([input_data])
    categorical_cols = ['profile_pic', 'sim_name_username', 'extern_url', 'private']

    # Encode categorical features
    for col in categorical_cols:
        input_df[col] = label_encoders[col].transform([input_df[col]])

    feature_columns = ['profile_pic', 'ratio_numlen_username', 'len_fullname', 
                       'ratio_numlen_fullname', 'sim_name_username', 'len_desc', 
                       'extern_url', 'private', 'num_posts', 'num_followers', 'num_following']
    input_df = input_df[feature_columns]

    prediction = model.predict(input_df)
    return "The account is likely fake." if prediction[0] == 1 else "The account is likely real."

# Check Instagram Account via Instaloader
def classify_account(profile):
    if profile.profile_pic_url == "No profile picture":
        return "❌ Fake (No Profile Picture)"
    if profile.mediacount < 0:
        return "❌ Fake (Less than 5 posts)"
    if profile.followees > profile.followers * 5:
        return "❌ Fake (Unbalanced following ratio)"
    if not profile.biography or profile.biography.strip() == "":
        return "❌ Fake (No bio)"
    return "✅ Real Account"

def check_instagram_account(username):
    L = instaloader.Instaloader()
    try:
        profile = instaloader.Profile.from_username(L.context, username)
        account_data = {
            "Username": profile.username,
            "Followers": profile.followers,
            "Following": profile.followees,
            "Posts": profile.mediacount,
            "Bio": profile.biography if profile.biography else "No bio",
            "Profile Picture": profile.profile_pic_url if profile.profile_pic_url else "No profile picture",
        }
        account_data["Status"] = classify_account(profile)
        return account_data
    except:
        return None

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        model, label_encoders = load_model()
        input_data = {
            'profile_pic': request.form['profile_pic'],
            'ratio_numlen_username': float(request.form['ratio_numlen_username']),
            'len_fullname': int(request.form['len_fullname']),
            'ratio_numlen_fullname': float(request.form['ratio_numlen_fullname']),
            'sim_name_username': request.form['sim_name_username'],
            'len_desc': int(request.form['len_desc']),
            'extern_url': request.form['extern_url'],
            'private': request.form['private'],
            'num_posts': int(request.form['num_posts']),
            'num_followers': int(request.form['num_followers']),
            'num_following': int(request.form['num_following'])
        }
        result = predict_fake_account(input_data, model, label_encoders)
        return jsonify({'result': result})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/check_instagram', methods=['POST'])
def check_instagram():
    username = request.form['username']
    data = check_instagram_account(username)
    if data:
        return jsonify(data)
    else:
        return jsonify({'error': 'Account not found or private.'})

if __name__ == '__main__':
    app.run(debug=True)
