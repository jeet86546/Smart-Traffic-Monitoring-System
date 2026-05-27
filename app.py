"""
Flask web application for traffic counting system
"""
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from werkzeug.utils import secure_filename
import os
import sys
import threading
from datetime import datetime

# Add the Traffic Counter directory to path
TRAFFIC_COUNTER_DIR = os.path.join(os.path.dirname(__file__), 'Traffic Counter')
sys.path.insert(0, TRAFFIC_COUNTER_DIR)

from traffic_processor import TrafficCounter

# Flask configuration
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 1000 * 1024 * 1024  # 1GB max file size
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(os.path.dirname(__file__), 'processing_results')

# Allowed extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# Create folders if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Global state for tracking processes
processing_state = {
    'is_processing': False,
    'progress': 0,
    'total_frames': 0,
    'current_frame': 0,
    'current_job': None,
    'job_id': None,
    'status': 'idle'
}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def progress_callback(current_frame, total_frames):
    """Callback to track processing progress"""
    processing_state['current_frame'] = current_frame
    processing_state['total_frames'] = total_frames
    processing_state['progress'] = int((current_frame / total_frames) * 100) if total_frames > 0 else 0


@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle video file upload"""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': f'File type not allowed. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
    
    try:
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
        filename = timestamp + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
        
        return jsonify({
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'size_mb': round(file_size_mb, 2),
            'message': f'File uploaded successfully ({file_size_mb:.2f} MB)'
        }), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/process', methods=['POST'])
def process_video():
    """Process the uploaded video"""
    if processing_state['is_processing']:
        return jsonify({'success': False, 'error': 'Another video is currently being processed'}), 400
    
    data = request.get_json()
    video_path = data.get('filepath')
    
    if not video_path or not os.path.exists(video_path):
        return jsonify({'success': False, 'error': 'Video file not found'}), 400
    
    # Create unique output directory for this job
    job_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(app.config['OUTPUT_FOLDER'], job_id)
    os.makedirs(output_dir, exist_ok=True)
    
    processing_state['is_processing'] = True
    processing_state['progress'] = 0
    processing_state['current_frame'] = 0
    processing_state['job_id'] = job_id
    processing_state['status'] = 'processing'
    
    def process_in_background():
        """Process video in background thread"""
        try:
            counter = TrafficCounter()
            result = counter.process_video(
                video_path,
                output_dir,
                progress_callback=progress_callback
            )
            
            processing_state['is_processing'] = False
            processing_state['status'] = 'completed'
            processing_state['current_job'] = result
            
            print(f"\n✓ Processing complete: {result['vehicle_count']} vehicles detected")
        except Exception as e:
            processing_state['is_processing'] = False
            processing_state['status'] = 'error'
            processing_state['current_job'] = {'error': str(e)}
            print(f"\n✗ Processing error: {str(e)}")
    
    # Start processing in background thread
    thread = threading.Thread(target=process_in_background, daemon=True)
    thread.start()
    
    return jsonify({
        'success': True,
        'job_id': job_id,
        'message': 'Video processing started'
    }), 200


@app.route('/api/progress', methods=['GET'])
def get_progress():
    """Get current processing progress"""
    return jsonify({
        'is_processing': processing_state['is_processing'],
        'progress': processing_state['progress'],
        'current_frame': processing_state['current_frame'],
        'total_frames': processing_state['total_frames'],
        'status': processing_state['status']
    }), 200


@app.route('/api/results', methods=['GET'])
def get_results():
    """Get processing results"""
    job_id = request.args.get('job_id')
    
    if not processing_state['current_job']:
        return jsonify({'success': False, 'error': 'No completed job found'}), 404
    
    return jsonify({
        'success': True,
        'results': processing_state['current_job'],
        'job_id': job_id
    }), 200


@app.route('/api/download/<job_id>/<file_type>', methods=['GET'])
def download_file(job_id, file_type):
    """Download output files"""
    output_dir = os.path.join(app.config['OUTPUT_FOLDER'], job_id)
    
    if file_type == 'video':
        file_path = os.path.join(output_dir, 'traffic_output.mp4')
        filename = f'traffic_output_{job_id}.mp4'
    elif file_type == 'summary':
        file_path = os.path.join(output_dir, 'detection_summary.txt')
        filename = f'detection_summary_{job_id}.txt'
    elif file_type == 'count':
        file_path = os.path.join(output_dir, 'vehicle_count.txt')
        filename = f'vehicle_count_{job_id}.txt'
    else:
        return jsonify({'success': False, 'error': 'Invalid file type'}), 400
    
    if not os.path.exists(file_path):
        return jsonify({'success': False, 'error': 'File not found'}), 404
    
    try:
        return send_file(file_path, as_attachment=True, download_name=filename)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get history of processed jobs"""
    jobs = []
    output_base = app.config['OUTPUT_FOLDER']
    
    if os.path.exists(output_base):
        for job_dir in sorted(os.listdir(output_base), reverse=True)[:10]:  # Last 10 jobs
            job_path = os.path.join(output_base, job_dir)
            if os.path.isdir(job_path):
                try:
                    count_file = os.path.join(job_path, 'vehicle_count.txt')
                    vehicle_count = "N/A"
                    if os.path.exists(count_file):
                        with open(count_file, 'r') as f:
                            count_content = f.read()
                            vehicle_count = count_content.split('\n')[0] if count_content else "N/A"
                    
                    jobs.append({
                        'job_id': job_dir,
                        'vehicle_count': vehicle_count,
                        'timestamp': job_dir
                    })
                except:
                    pass
    
    return jsonify({'success': True, 'jobs': jobs}), 200


@app.route('/api/cleanup', methods=['POST'])
def cleanup_files():
    """Clean up old uploaded and result files"""
    try:
        import shutil
        
        # Clean up uploads folder
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        
        return jsonify({'success': True, 'message': 'Cleanup successful'}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# Error handling
@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({'success': False, 'error': 'File is too large. Maximum 1GB allowed'}), 413


@app.errorhandler(500)
def internal_error(error):
    """Handle internal server error"""
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("Starting Traffic Counter Web Application...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)
