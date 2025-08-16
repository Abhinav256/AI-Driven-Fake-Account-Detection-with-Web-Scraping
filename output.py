import streamlit as st
import pandas as pd
import joblib
import instaloader

def load_model():
    model = joblib.load('fake_account_classifier.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    return model, label_encoders

def predict_fake_account(input_data, model, label_encoders):
    input_df = pd.DataFrame(input_data)
    categorical_cols = ['profile_pic', 'sim_name_username', 'extern_url', 'private']
    for col in categorical_cols:
        input_df[col] = label_encoders[col].transform(input_df[col])
    feature_columns = ['profile_pic', 'ratio_numlen_username', 'len_fullname', 
                       'ratio_numlen_fullname', 'sim_name_username', 'len_desc', 
                       'extern_url', 'private', 'num_posts', 'num_followers', 'num_following']
    input_df = input_df[feature_columns]
    prediction = model.predict(input_df)
    return "The account is likely fake." if prediction[0] == 1 else "The account is likely real."

def classify_account(profile):
    if profile.profile_pic_url == "No profile picture":
        return "❌ Fake (No Profile Picture)"
    if profile.mediacount < 5:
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

st.title("Fake Social Media Account Identifier")

choice = st.radio("Choose an Option:", ["Predict Fake Account (Manual Input)", "Check Instagram Account (By Username)"])

if choice == "Predict Fake Account (Manual Input)":
    model, label_encoders = load_model()
    profile_pic = st.selectbox("Profile Picture", ["Yes", "No"])
    ratio_numlen_username = st.number_input("Ratio of Numeric Characters in Username", min_value=0.0, max_value=1.0)
    len_fullname = st.number_input("Length of Full Name", min_value=0)
    ratio_numlen_fullname = st.number_input("Ratio of Numeric Characters in Full Name", min_value=0.0, max_value=1.0)
    sim_name_username = st.selectbox("Similarity of Name and Username", ["Full match", "Partial match", "No match"])
    len_desc = st.number_input("Length of Description", min_value=0)
    extern_url = st.selectbox("External URL", ["Yes", "No"])
    private = st.selectbox("Account Privacy", ["Yes", "No"])
    num_posts = st.number_input("Number of Posts", min_value=0)
    num_followers = st.number_input("Number of Followers", min_value=0)
    num_following = st.number_input("Number of Following", min_value=0)

    user_input = {
        'profile_pic': [profile_pic],
        'ratio_numlen_username': [ratio_numlen_username],
        'len_fullname': [len_fullname],
        'ratio_numlen_fullname': [ratio_numlen_fullname],
        'sim_name_username': [sim_name_username],
        'len_desc': [len_desc],
        'extern_url': [extern_url],
        'private': [private],
        'num_posts': [num_posts],
        'num_followers': [num_followers],
        'num_following': [num_following]
    }

    if st.button("Predict"):
        result = predict_fake_account(user_input, model, label_encoders)
        st.write(result)

elif choice == "Check Instagram Account (By Username)":
    username = st.text_input("Enter Instagram Username:")
    if st.button("Check Account"):
        data = check_instagram_account(username)
        if data:
            st.subheader("Account Details")
            for key, value in data.items():
                st.write(f"**{key}:** {value}")
            st.subheader("Verdict:")
            st.success(data["Status"]) if "Real" in data["Status"] else st.error(data["Status"])
        else:
            st.error("Account not found or private.")
