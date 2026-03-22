"""
app/core/exceptions.py
───────────────────────
Custom exception hierarchy.

Each exception now carries three attributes that exception_handlers.py uses
to build a safe HTTP response:

    http_status     — the HTTP status code to return
    error_code      — machine-readable string (safe to expose to clients)
    safe_message    — human-readable message (safe to expose to clients)
    internal_detail — full detail for server logs only (never in response)

This means exception_handlers.py can build a clean response from any
BaseAppException without ever exposing raw str(exc) to the client.
"""


class BaseAppException(Exception):
    """
    Base for all application exceptions.

    Subclasses set class-level defaults for http_status, error_code,
    and safe_message. Callers can override safe_message per-raise if needed,
    and always pass the full detail as the first positional argument —
    that becomes internal_detail (logged server-side, never in response).
    """
    http_status:  int = 500
    error_code:   str = "INTERNAL_ERROR"
    safe_message: str = "An unexpected error occurred."

    def __init__(self, internal_detail: str = "", safe_message: str | None = None):
        super().__init__(internal_detail)
        self.internal_detail = internal_detail
        if safe_message is not None:
            self.safe_message = safe_message


# ── File / upload errors ───────────────────────────────────────────────────

class FileSizeExceededError(BaseAppException):
    http_status  = 413
    error_code   = "FILE_TOO_LARGE"
    safe_message = "The uploaded file exceeds the maximum allowed size."

class UnsupportedFileTypeError(BaseAppException):
    http_status  = 415
    error_code   = "UNSUPPORTED_FILE_TYPE"
    safe_message = "File type is not supported. Please upload PDF, XLSX, CSV, or DOCX."

class InvalidMimeTypeError(BaseAppException):
    http_status  = 415
    error_code   = "INVALID_MIME_TYPE"
    safe_message = "The file's content does not match its extension."


# ── Extraction / LLM errors ────────────────────────────────────────────────

class TextExtractionError(BaseAppException):
    http_status  = 422
    error_code   = "TEXT_EXTRACTION_FAILED"
    safe_message = "Could not extract text from the document. It may be blank or image-based."

class LLMCallFailedError(BaseAppException):
    http_status  = 502
    error_code   = "LLM_CALL_FAILED"
    safe_message = "The AI service is temporarily unavailable. Please try again shortly."

class PromptInjectionError(BaseAppException):
    http_status  = 400
    error_code   = "PROMPT_INJECTION_DETECTED"
    safe_message = "The document contains content that cannot be processed."

class NonPaymentFileError(BaseAppException):
    http_status  = 422
    error_code   = "NON_PAYMENT_DOCUMENT"
    safe_message = "The document does not appear to be a payment-related file."

class SchemaValidationFailedError(BaseAppException):
    http_status  = 422
    error_code   = "SCHEMA_VALIDATION_FAILED"
    safe_message = "Extracted data did not pass validation. Please retry or check the document."

class LowConfidenceScoreError(BaseAppException):
    http_status  = 422
    error_code   = "LOW_CONFIDENCE_SCORE"
    safe_message = "Extraction confidence is too low to return a reliable result."


# ── Virus scan ─────────────────────────────────────────────────────────────

class InfectedFileError(BaseAppException):
    http_status  = 400
    error_code   = "VIRUS_DETECTED"
    safe_message = "The uploaded file failed the security scan."

class VirusScanError(BaseAppException):
    http_status  = 400
    error_code   = "VIRUS_DETECTED"
    safe_message = "The uploaded file failed the security scan."


# ── Auth errors ────────────────────────────────────────────────────────────

class UnauthorizedError(BaseAppException):
    http_status  = 401
    error_code   = "UNAUTHORIZED"
    safe_message = "Authentication failed. Please log in and try again."

class ConflictError(BaseAppException):
    http_status  = 409
    error_code   = "CONFLICT"
    safe_message = "A resource with the same identifier already exists."

class NotFoundError(BaseAppException):
    http_status  = 404
    error_code   = "NOT_FOUND"
    safe_message = "The requested resource was not found."