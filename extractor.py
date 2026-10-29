import os
import json
from dotenv import load_dotenv
from apify_client import ApifyClient

# Load environment variables from the .env file
load_dotenv()

# Retrieve the token securely
api_token = os.getenv("APIFY_API_TOKEN")

if not api_token:
    raise ValueError("API token not found! Make sure APIFY_API_TOKEN is set in your .env file.")

# Initialize the ApifyClient with the hidden token
client = ApifyClient(api_token)

# Prepare the Actor input
run_input = {
    "databases": ["jtrp"],
    "maxResultsPerDatabase": 3000,
    "queries": [],
    "dateFrom": "",
    "dateTo": "",
}

# Run the Actor and wait for it to finish
print("Running the Actor... Please wait.")
run = client.actor("1TpGN2wPrBn6diUXk").call(run_input=run_input)

# Fetch all Actor results from the run's dataset
dataset_items = list(client.dataset(run.default_dataset_id).iterate_items())

# Function to generate a unique filename
def get_unique_filename(base_name="results", extension=".json"):
    filename = f"{base_name}{extension}"
    counter = 1
    while os.path.exists(filename):
        filename = f"{base_name}_{counter}{extension}"
        counter += 1
    return filename

# Save the data to the JSON file
output_file = get_unique_filename("jtrp_results", ".json")

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(dataset_items, f, ensure_ascii=False, indent=4)

print(f"Saved {len(dataset_items)} items to '{output_file}'")