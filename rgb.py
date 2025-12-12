"""
Standalone RGB Data Processing Function

This is a standalone version of RgbData that can be used without Flask.
Suitable for AWS Lambda, testing, or other serverless environments.
"""

import datetime
import traceback
from rgbprocessor import RgbDataProcessor


def process_rgb_data_standalone(
    job_id,
    timestamp,
    rgb_data,
    username=None,
    store_firebase=True,
    store_database=True,
    log_analytics=True,
    headers=None
):
    """
    Process RGB data and return vital signs (standalone function, no Flask).
    
    Args:
        job_id (str): Unique identifier for the processing session
        timestamp (int): Unix timestamp in milliseconds
        rgb_data (dict): RGB data dictionary with ROI data
            Format: {
                'bigForehead': {'r': [...], 'g': [...], 'b': [...], 'timestamps': [...]},
                'smallForehead': {...},
                'leftCheek': {...},
                'rightCheek': {...},
                'cheeksNose': {...},
                'face': {...}
            }
        username (str, optional): Username for the request (default: None)
        store_firebase (bool): Whether to store in Firebase (default: True)
        store_database (bool): Whether to store in MongoDB (default: True)
        log_analytics (bool): Whether to log analytics (default: True)
        headers (dict, optional): Request headers for analytics (default: None)
    
    Returns:
        dict: Response dictionary with success status and processed data
        Format: {
            'success': bool,
            'message': str,
            'sessionId': str,
            'dataPointsReceived': int,
            'processedData': dict,
            'error': str (if error occurred)
        }
    
    Raises:
        ValueError: If required fields are missing
        Exception: If processing fails
    """
    try:
        # Validate required fields
        if not job_id:
            raise ValueError("Missing required field: job_id")
        if not timestamp:
            raise ValueError("Missing required field: timestamp")
        if not rgb_data:
            raise ValueError("Missing required field: rgbData")
        
        # Validate rgb_data structure
        required_rois = ['bigForehead', 'smallForehead', 'leftCheek', 'rightCheek', 'cheeksNose', 'face']
        missing_rois = [roi for roi in required_rois if roi not in rgb_data]
        if missing_rois:
            print(f"[WARNING] Missing ROIs: {missing_rois}")
        
        # Convert timestamp to datetime
        milliseconds = 1000
        request_time = datetime.datetime.fromtimestamp(
            timestamp / milliseconds, datetime.timezone.utc
        )
        
        # Process RGB data
        processor = RgbDataProcessor()
        processed_data = processor.process_rgb_data(
            job_id=job_id,
            rgb_data=rgb_data
        )
        
        # Add metadata
        processed_data['request_time'] = request_time.isoformat()
        if username:
            processed_data['username'] = username
        
        # Format data for response
        formatted_data = processor.format_data(processed_data)
        
        # Store in Firebase (optional)
        if store_firebase:
            try:
                from backend.firebase import firebase
                firebase.insert(f'{job_id}', formatted_data)
            except Exception as e:
                print(f"[WARNING] Firebase storage failed: {e}")
        
        # Store in database (optional)
        if store_database:
            try:
                from backend.database import DB
                db = DB('nervotec', 'rgb_estimates')
                db_entry = {
                    'job_id': job_id,
                    'username': username or 'anonymous',
                    'timestamp': timestamp,
                    'processed_data': formatted_data,
                    'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat()
                }
                db.put_to_db(db_entry)
            except Exception as e:
                print(f"[WARNING] Database storage failed: {e}")
        
        # Analytics logging (optional)
        if log_analytics:
            try:
                from backend.analytics import AnalyticsService
                analytics = AnalyticsService()
                analytics.log_scan_request(
                    job_id=job_id,
                    username=username or 'anonymous',
                    request_time=request_time,
                    headers=headers or {},
                    extra={'source': 'rgb-data'}
                )
            except Exception as e:
                print(f"[WARNING] Analytics logging failed: {e}")
        
        # Calculate data points received
        data_points_received = sum(
            len(roi_data['r']) for roi_data in rgb_data.values()
        )
        
        # Return success response
        return {
            "success": True,
            "message": "RGB data received and processed",
            "sessionId": job_id,
            "dataPointsReceived": data_points_received,
            "processedData": formatted_data
        }
        
    except ValueError as ve:
        # Validation errors
        traceback.print_exc()
        return {
            "success": False,
            "error": {
                "code": "VALIDATION_ERROR",
                "message": str(ve)
            },
            "sessionId": job_id if 'job_id' in locals() else None
        }
    except Exception as e:
        # Internal server errors
        traceback.print_exc()
        return {
            "success": False,
            "error": {
                "code": "PROCESSING_ERROR",
                "message": f"Error processing RGB data: {str(e)}"
            },
            "sessionId": job_id if 'job_id' in locals() else None
        }


def process_rgb_data_from_dict(input_data, username=None):
    """
    Convenience function to process RGB data from a dictionary (like Flask request.json).
    
    Args:
        input_data (dict): Input dictionary with job_id, timestamp, rgbData
        username (str, optional): Username for the request
    
    Returns:
        dict: Response dictionary (same as process_rgb_data_standalone)
    """
    # Validate required fields
    required_fields = ['job_id', 'timestamp', 'rgbData']
    missing_fields = [field for field in required_fields if field not in input_data]
    
    if missing_fields:
        return {
            "success": False,
            "error": {
                "code": "MISSING_FIELDS",
                "message": f"Missing fields: {', '.join(missing_fields)}"
            }
        }
    
    return process_rgb_data_standalone(
        job_id=input_data['job_id'],
        timestamp=input_data['timestamp'],
        rgb_data=input_data['rgbData'],
        username=username
    )


