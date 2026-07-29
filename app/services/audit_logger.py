import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

class AuditLogger:
    """Handles structured logging for compliance and audit trails."""
    
    def __init__(self, log_dir: str = "logs/audit"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Standard logger for console/file
        self.logger = logging.getLogger("sanjeevani-audit")
        self.logger.setLevel(logging.INFO)
        
        # Add file handler if not present
        if not self.logger.handlers:
            log_file = self.log_dir / f"audit_{datetime.now().strftime('%Y%m')}.log"
            fh = logging.FileHandler(log_file)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            fh.setFormatter(formatter)
            self.logger.addHandler(fh)

    def log_triage_event(self, 
                         session_id: str, 
                         request_data: Dict[str, Any], 
                         triage_result: Dict[str, Any],
                         model_info: Dict[str, Any]):
        """Log a complete triage event in structured JSON format."""
        
        # Handle Enum serialization
        level = triage_result.get("level")
        if hasattr(level, 'value'):
            level = level.value
            
        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": "triage_assessment",
            "session_id": session_id,
            "request": {
                "age": request_data.get("age"),
                "gender": request_data.get("gender"),
                "language": request_data.get("language"),
                "has_file": request_data.get("file_path") is not None
            },
            "analysis": {
                "symptoms": triage_result.get("symptoms_identified"),
                "level": level,
                "emergency_flags": triage_result.get("emergency_flags"),
                "response_source": triage_result.get("response_source")
            },
            "model": model_info,
            "compliance": {
                "disclaimer_shown": True,
                "version": "1.0.0"
            }
        }
        
        # Log as a single JSON line for easy parsing later
        self.logger.info(json.dumps(event))
        
        # Also save individual session files for detailed review if needed
        session_file = self.log_dir / f"session_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(session_file, 'w') as f:
            json.dump(event, f, indent=2)
            
    def log_error(self, session_id: str, error_msg: str, context: Dict[str, Any] = None):
        """Log system errors with context."""
        error_event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": "system_error",
            "session_id": session_id,
            "error": error_msg,
            "context": context or {}
        }
        self.logger.error(json.dumps(error_event))
