from calculate_estimates import calculate_estimates
import traceback
import numpy as np
from scipy import signal



class RgbDataProcessor:
    """
    Processes RGB data using existing Nervotec algorithms.
    """
    
    def __init__(self):
        # ROI mapping from frontend names to backend indices
        self.roi_mapping = {
            'bigForehead': 0,      # Big Forehead
            'smallForehead': 1,    # Small Forehead  
            'cheeksNose': 2,       # Cheeks and Nose
            'leftCheek': 3,        # Left Cheek
            'rightCheek': 4,       # Right Cheek
            'face': 5              # Crop Face
        }
    
    def process_rgb_data(self, job_id, rgb_data):
        """
        Process RGB data using existing Nervotec algorithms.
        """
        try:
            # Convert frontend RGB data to backend format
            rgb_signal, fps = self.convert_frontend_rgb_to_signal(rgb_data)
            
            # Create a minimal config for processing
            # config = self.create_minimal_config(job_id)
            
            # Initialize Nervotec processor
            # nervotec = Nervotec(job_id)
            # nervotec.device_id = None
            
            # Calculate estimates using existing algorithms
            estimates, _, _, _ = calculate_estimates(
                attempt_id=job_id,
                rgb_signal=rgb_signal,
                fps=fps,
                window_count=1,
            )
            
            # Add RGB-specific metadata
            estimates['processing_method'] = 'rgb_direct'
            estimates['roi_count'] = len(rgb_data)
            
            return estimates
            
        except Exception as e:
            traceback.print_exc()
            raise Exception(f"Error processing RGB data: {str(e)}")
    
    def convert_frontend_rgb_to_signal(self, rgb_data):
        """
        Convert frontend RGB data structure to numpy array format expected by Nervotec.
        
        Frontend format: {roi_name: {r: [...], g: [...], b: [...], timestamps: [...]}}
        Backend format: numpy array (6, 3, window_length)
        """
        # Get the first ROI to determine time range and window length
        first_roi = next(iter(rgb_data.values()))
        original_timestamps = np.array(first_roi['timestamps'])
        window_length = len(original_timestamps)
        
        # Calculate target sampling rate based on timespan and desired number of points
        time_span = original_timestamps[-1] - original_timestamps[0]
        target_fps = window_length / time_span  # Hz
        
        # Initialize RGB signal array
        rgb_signal = np.zeros((6, 3, window_length))
        
        # Fill the array with resampled RGB data
        for roi_name, roi_index in self.roi_mapping.items():
            if roi_name in rgb_data:
                roi_data = rgb_data[roi_name]
                timestamps = np.array(roi_data['timestamps'])
                
                # Calculate actual sampling times
                t = (timestamps - timestamps[0]) / (timestamps[-1] - timestamps[0]) * window_length
                
                # Resample each channel using scipy.signal.resample
                # This preserves frequency content better than interpolation
                rgb_signal[roi_index, 0, :] = signal.resample(roi_data['r'], window_length,t=t)[0]  # Red channel
                rgb_signal[roi_index, 1, :] = signal.resample(roi_data['g'], window_length,t=t)[0]  # Green channel
                rgb_signal[roi_index, 2, :] = signal.resample(roi_data['b'], window_length,t=t)[0]  # Blue channel


        
        return rgb_signal, target_fps
    
    
    def format_data(self, estimates):
        """
        Format the estimates data to the frontend format.
        """
        print(estimates)
        formatted_data = {
            'request_time': estimates['request_time'],
            'username': estimates['username'],
            'job_id': estimates['job_id'],
            'averaged_results': {
                'windowcount': 1,
                'SPO2': int(round(float(estimates.get('SPO2', 0)))),
                'HR': int(round(float(estimates.get('HR', 0)))), 
                'RR': int(round(float(estimates.get('RR', 0)))),
                'RMSSD': int(round(float(estimates.get('RMSSD', 0)))),
                'SDNN': int(round(float(estimates.get('SDNN', 0)))),
                'PNN50': int(round(float(estimates.get('PNN50', 0)))),
                'SBP': int(round(float(estimates.get('SBP', 0)))),
                'DBP': int(round(float(estimates.get('DBP', 0)))),
                'HEMOGLOBIN': float(estimates.get('HEMOGLOBIN', 0)),
                'GLUCOSE': float(estimates.get('GLUCOSE', 0)),
                'HEALTHSCORE': int(round(float(estimates.get('HEALTH_SCORE', 0)))),
                'STRESS_LEVEL': estimates.get('STRESS_LEVEL', 'Unknown')
            }
        }
        return formatted_data