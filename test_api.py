import requests

# Deployed URL
URL = "https://id-fraud-api-310110033138.us-central1.run.app/predict"

# Path to sample image
FILE_PATH = "example_request/authentic.png"
# You may uncomment next line to predict fraudulent sample
# FILE_PATH = "example_request/fraudulent.png"


def test_api():
    try:
        with open(FILE_PATH, "rb") as f:
            files = {"file": f}
            response = requests.post(URL, files=files)

        print("Status Code:", response.status_code)

        if response.status_code == 200:
            print("Response:", response.json())
        else:
            print("Error:", response.text)

    except Exception as e:
        print("Request failed:", str(e))


if __name__ == "__main__":
    test_api()
