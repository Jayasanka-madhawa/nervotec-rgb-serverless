"""
Test script to process RGB data from JSON file using standalone function
"""

import json
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rgb import process_rgb_data_from_dict


def process_rgb_from_file(json_file_path):
    """
    Read RGB data from JSON file and process it.
    
    Args:
        json_file_path: Path to JSON file with RGB data
    """
    print("=" * 70)
    print(f"Processing RGB data from: {json_file_path}")
    print("=" * 70)
    
    try:
        # Read JSON file
        with open(json_file_path, 'r') as f:
            input_data = json.load(f)
        
        print(f"\n[INFO] Loaded JSON file")
        print(f"[INFO] Job ID: {input_data.get('job_id')}")
        print(f"[INFO] Timestamp: {input_data.get('timestamp')}")
        print(f"[INFO] RGB Data ROIs: {list(input_data.get('rgbData', {}).keys())}")
        
        # Count data points
        rgb_data = input_data.get('rgbData', {})
        if rgb_data:
            first_roi = next(iter(rgb_data.values()))
            num_points = len(first_roi.get('r', []))
            print(f"[INFO] Data points per ROI: {num_points}")
        
        # Process RGB data
        print(f"\n[INFO] Processing RGB data...")
        result = process_rgb_data_from_dict(
            input_data,
            username="testuser"
        )
        
        # Print results
        print("\n" + "=" * 70)
        print("PROCESSING RESULTS")
        print("=" * 70)
        
        if result.get("success"):
            print(f"\n[SUCCESS] Processing completed!")
            print(f"[INFO] Session ID: {result.get('sessionId')}")
            print(f"[INFO] Data Points Received: {result.get('dataPointsReceived')}")
            
            processed_data = result.get('processedData', {})
            if processed_data:
                averaged = processed_data.get('averaged_results', {})
                print(f"\n[INFO] Vital Signs Calculated:")
                print(f"  HR: {averaged.get('HR', 'N/A')} BPM")
                print(f"  RR: {averaged.get('RR', 'N/A')} breaths/min")
                print(f"  SPO2: {averaged.get('SPO2', 'N/A')}%")
                print(f"  SBP: {averaged.get('SBP', 'N/A')} mmHg")
                print(f"  DBP: {averaged.get('DBP', 'N/A')} mmHg")
                print(f"  RMSSD: {averaged.get('RMSSD', 'N/A')} ms")
                print(f"  SDNN: {averaged.get('SDNN', 'N/A')} ms")
                print(f"  PNN50: {averaged.get('PNN50', 'N/A')} ms")
                print(f"  Hemoglobin: {averaged.get('HEMOGLOBIN', 'N/A')} g/dL")
                print(f"  Glucose: {averaged.get('GLUCOSE', 'N/A')} mg/dL")
                print(f"  Health Score: {averaged.get('HEALTHSCORE', 'N/A')}")
                print(f"  Stress Level: {averaged.get('STRESS_LEVEL', 'N/A')}")
            
            print(f"\n[INFO] Full response:")
            print(json.dumps(result, indent=2))
        else:
            print(f"\n[ERROR] Processing failed!")
            error = result.get('error', {})
            print(f"[ERROR] Code: {error.get('code', 'UNKNOWN')}")
            print(f"[ERROR] Message: {error.get('message', 'Unknown error')}")
        
        return result
        
    except FileNotFoundError:
        print(f"\n[ERROR] File not found: {json_file_path}")
        print("[INFO] Make sure the file exists in the current directory")
        return None
    except json.JSONDecodeError as e:
        print(f"\n[ERROR] Invalid JSON: {e}")
        return None
    except Exception as e:
        print(f"\n[ERROR] Exception: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Process RGB data from JSON file')
    parser.add_argument('json_file', nargs='?', default='rgb_test_256pts.json',
                       help='Path to JSON file with RGB data (default: rgb_test_256pts.json)')
    parser.add_argument('--username', default='testuser',
                       help='Username for processing (default: testuser)')
    
    args = parser.parse_args()
    
    # Check if file exists
    if not os.path.exists(args.json_file):
        print(f"[ERROR] File not found: {args.json_file}")
        print(f"[INFO] Current directory: {os.getcwd()}")
        print(f"[INFO] Looking for file in: {os.path.abspath(args.json_file)}")
        sys.exit(1)
    
    result = process_rgb_from_file(args.json_file)
    
    if result and result.get("success"):
        print("\n" + "=" * 70)
        print("Test completed successfully!")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("Test failed - check errors above")
        print("=" * 70)
        sys.exit(1)