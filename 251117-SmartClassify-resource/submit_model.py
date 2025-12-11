"""
Script to submit a YOLO model to the SmartClassify contest system
Usage: python submit_model.py <model_path> <team_name>
"""
import requests
import sys
import os
from pathlib import Path

# API_BASE_URL = "http://localhost:8000"
API_BASE_URL = "https://backend.khoand0000.me"  # Use HTTPS for Cloudflare Tunnel

def submit_model(model_path: str, team_name: str):
    """
    Submit a YOLO model file to the contest system.
    
    Args:
        model_path: Path to the .pt model file
        team_name: Name of the team submitting the model
    """
    # Validate model file exists
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        return False
    
    if not model_path.endswith('.pt'):
        print("Error: Model file must be a .pt file")
        return False
    
    # Check if server is running
    try:
        response = requests.get(f"{API_BASE_URL}/api/health", timeout=5)
        if response.status_code != 200:
            print(f"Error: Server returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to server. Is it running?")
        print(f"Make sure the backend is running at {API_BASE_URL}")
        return False
    
    # Prepare the upload
    print(f"Submitting model: {model_path}")
    print(f"Team name: {team_name}")
    print("Uploading...")
    
    try:
        with open(model_path, 'rb') as f:
            files = {'file': (os.path.basename(model_path), f, 'application/octet-stream')}
            data = {'team_name': team_name}
            
            # Add headers for Cloudflare compatibility
            headers = {
                'User-Agent': 'SmartClassify-Client/1.0',
            }
            
            response = requests.post(
                f"{API_BASE_URL}/api/upload",
                files=files,
                data=data,
                headers=headers,
                timeout=300,  # 5 minutes timeout for large files
                allow_redirects=True
            )
        
        if response.status_code == 200:
            result = response.json()
            print("\n✓ Model submitted successfully!")
            print(f"  Submission ID: {result['id']}")
            print(f"  Status: {result['status']}")
            print(f"  Timestamp: {result['timestamp']}")
            print("\nThe model is being evaluated in the background.")
            print("Check the leaderboard or submission status to see results.")
            return True
        else:
            print(f"\n✗ Submission failed: {response.status_code}")
            print(f"  URL: {response.url}")
            print(f"  Request method: POST")
            try:
                error_detail = response.json()
                print(f"  Error: {error_detail.get('detail', 'Unknown error')}")
            except:
                print(f"  Response: {response.text[:500]}")  # First 500 chars
                print(f"  Headers: {dict(response.headers)}")
            
            # Additional debugging for 405 errors
            if response.status_code == 405:
                print("\n  Troubleshooting 405 Method Not Allowed:")
                print("  1. Check if Cloudflare Tunnel is properly forwarding POST requests")
                print("  2. Verify the backend server is running and accessible")
                print("  3. Try accessing the API directly: curl -X POST https://backend.khoand0000.me/api/upload")
                print("  4. Check Cloudflare Tunnel logs for any blocking rules")
            
            return False
            
    except FileNotFoundError:
        print(f"Error: Model file not found: {model_path}")
        return False
    except Exception as e:
        print(f"Error during submission: {str(e)}")
        return False

def check_submission_status(submission_id: int):
    """Check the status of a submission"""
    try:
        response = requests.get(f"{API_BASE_URL}/api/submissions/{submission_id}", timeout=5)
        if response.status_code == 200:
            result = response.json()
            print(f"\nSubmission Status:")
            print(f"  ID: {result['id']}")
            print(f"  Team: {result['team_name']}")
            print(f"  Status: {result['status']}")
            if result['map_score'] is not None:
                print(f"  mAP@0.5:0.95: {result['map_score']:.4f} ({result['map_score']*100:.2f}%)")
            if result['error_message']:
                print(f"  Error: {result['error_message']}")
            return result
        else:
            print(f"Error checking status: {response.status_code}")
            return None
    except Exception as e:
        print(f"Error: {str(e)}")
        return None

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python submit_model.py <model_path> <team_name>")
        print("\nExample:")
        print("  python submit_model.py yolov8s.pt TeamAlpha")
        print("\nOptional: Check submission status")
        print("  python submit_model.py --status <submission_id>")
        sys.exit(1)
    
    if sys.argv[1] == "--status":
        # Check status mode
        try:
            submission_id = int(sys.argv[2])
            check_submission_status(submission_id)
        except (ValueError, IndexError):
            print("Error: Invalid submission ID")
            sys.exit(1)
    else:
        # Submit mode
        model_path = sys.argv[1]
        team_name = sys.argv[2]
        
        success = submit_model(model_path, team_name)
        sys.exit(0 if success else 1)

