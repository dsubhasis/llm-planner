# This script has been converted into a command-line tool to interact
# with the Google Gemini API using Python and the 'requests' library.
# It now requests a structured JSON response representing a query plan.
#
# To run this file:
# 1. Install the 'requests' library if you haven't already:
#    pip install requests
# 2. Save the file as 'gemini_hello_world.py'.
# 3. Run it from your terminal with a prompt that asks for a plan:
#    python gemini_hello_world.py "Generate a query plan to determine the best dog breed for a small apartment."

import requests
import json
import argparse


def call_gemini_api(user_prompt):
    """
    Calls the Gemini API with a given prompt and requests a structured JSON response
    that outlines a thought process or query plan.

    Args:
        user_prompt (str): The prompt to send to the Gemini API.
    """
    # --- Configuration ---
    api_key = "AIzaSyBWyNSfwPpADRPkdOfrpzWuqw9lEmvEbt0"
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={api_key}"

    # --- Define the JSON Schema for the query plan ---
    # This schema instructs the model to return a JSON object containing a list of steps.
    json_schema =  {
        "type": "OBJECT",
        "properties": {
            "query_plan": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "step": {"type": "INTEGER"},
                        "action": {"type": "STRING"}
                    },
                    "required": ["step", "action"]
                }
            }
        },
        "required": ["query_plan"]
    }

    # --- Construct the Request ---
    # The payload includes the prompt and the generationConfig to enforce JSON output.
    payload = {
        "contents": [{
            "parts": [{
                "text": user_prompt
            }]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": json_schema,
        }
    }

    headers = {
        "Content-Type": "application/json"
    }

    print("Sending prompt to Gemini (expecting a JSON query plan)...")
    print("-" * 60)

    try:
        # --- Make the API Call ---
        response = requests.post(api_url, headers=headers, data=json.dumps(payload))

        # Raise an exception for bad status codes (4xx or 5xx)
        response.raise_for_status()

        # --- Process the Response ---
        result = response.json()

        # Extract the text part, which should be a JSON string
        candidate = result.get("candidates", [{}])[0]
        content_part = candidate.get("content", {}).get("parts", [{}])[0]
        json_string = content_part.get("text", "{}")

        # Parse the JSON string into a Python dictionary
        structured_response = json.loads(json_string)

        print("Gemini's Query Plan (JSON Response):")
        # Pretty-print the JSON object
        print(json.dumps(structured_response, indent=2))

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")
        print(f"Response body: {response.text}")
    except json.JSONDecodeError:
        print("Error: Failed to decode JSON from the response.")
        print(f"Raw response: {json_string}")
    except Exception as err:
        print(f"An other error occurred: {err}")


def main():
    """
    Parses command-line arguments and runs the API call.
    """
    parser = argparse.ArgumentParser(
        description="A command-line tool to get a structured query plan from the Gemini API.")
    parser.add_argument("prompt", type=str, help="The prompt asking the Gemini API to return the chain of thoughts in SQL Like QUery tree format")

    # Use parse_known_args() to ignore extra arguments from environments like Jupyter
    args, unknown = parser.parse_known_args()

    if not args.prompt:
        print("Error: Please provide a prompt.")
        parser.print_help()
        return

    call_gemini_api(args.prompt)


# --- Run the main function ---
if __name__ == "__main__":
    main()

