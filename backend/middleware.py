"""Production-ready middleware for connection management and error handling"""
import asyncio
import time
import logging
from typing import Callable
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp
from collections import deque

logger = logging.getLogger(__name__)

class CircuitBreaker:
    """Circuit breaker pattern to prevent cascading failures"""
    def __init__(self, failure_threshold=5, timeout=60, half_open_timeout=30):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.half_open_timeout = half_open_timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = 'closed'  # closed, open, half_open
        
    def call(self, func: Callable, *args, **kwargs):
        """Execute function with circuit breaker protection"""
        if self.state == 'open':
            if time.time() - self.last_failure_time > self.timeout:
                self.state = 'half_open'
                logger.info("Circuit breaker: Moving to half-open state")
            else:
                raise Exception("Circuit breaker is OPEN - service unavailable")
        
        try:
            result = func(*args, **kwargs)
            if self.state == 'half_open':
                self.state = 'closed'
                self.failure_count = 0
                logger.info("Circuit breaker: Moving to closed state")
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.failure_count >= self.failure_threshold:
                self.state = 'open'
                logger.error(f"Circuit breaker: OPENED after {self.failure_count} failures")
            
            raise

class RequestQueue:
    """Queue to manage concurrent requests"""
    def __init__(self, max_concurrent=10):
        self.max_concurrent = max_concurrent
        self.current_requests = 0
        self.queue = deque()
        self.lock = asyncio.Lock()
        
    async def acquire(self):
        """Acquire a slot in the queue (avoid holding lock across await to prevent deadlock)"""
        async with self.lock:
            if self.current_requests < self.max_concurrent:
                self.current_requests += 1
                return True
            future = asyncio.Future()
            self.queue.append(future)
        await future  # release lock before waiting
        async with self.lock:
            self.current_requests += 1
        return True
    
    async def release(self):
        """Release a slot in the queue"""
        async with self.lock:
            self.current_requests -= 1
            if self.queue:
                next_future = self.queue.popleft()
                next_future.set_result(True)

# Global instances
circuit_breaker = CircuitBreaker()
request_queue = RequestQueue(max_concurrent=20)

class ProductionMiddleware(BaseHTTPMiddleware):
    """Production-ready middleware with timeout, error handling, and queue management"""
    
    def __init__(self, app: ASGIApp, timeout: float = 90.0):  # Increased to 90 seconds
        super().__init__(app)
        self.timeout = timeout
        
    async def dispatch(self, request: Request, call_next):
        """Process request with production safeguards"""
        start_time = time.time()
        
        # Skip queue and use short timeout for light endpoints
        LIGHT_PATHS = ('/health', '/', '/api/data/states', '/api/data/districts')
        if request.url.path in LIGHT_PATHS:
            try:
                response = await asyncio.wait_for(call_next(request), timeout=15.0)
                return response
            except asyncio.TimeoutError:
                return JSONResponse(
                    status_code=504,
                    content={"error": "Request timeout", "message": "Request timeout"}
                )
        
        # Acquire queue slot for heavier endpoints
        try:
            await request_queue.acquire()
        except Exception as e:
            logger.error(f"Failed to acquire queue slot: {str(e)}")
            return JSONResponse(
                status_code=503,
                content={"error": "Service busy", "message": "Too many concurrent requests"}
            )
        
        try:
            # Process request with timeout
            try:
                response = await asyncio.wait_for(call_next(request), timeout=self.timeout)
                
                # Add performance headers
                process_time = time.time() - start_time
                response.headers["X-Process-Time"] = str(round(process_time, 3))
                
                return response
                
            except asyncio.TimeoutError:
                logger.error(f"Request timeout: {request.url.path} after {self.timeout}s")
                return JSONResponse(
                    status_code=504,
                    content={
                        "error": "Request timeout",
                        "message": f"The request took longer than {self.timeout} seconds",
                        "path": request.url.path
                    }
                )
                
        except Exception as e:
            logger.error(f"Error processing request {request.url.path}: {str(e)}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Internal server error",
                    "message": "An unexpected error occurred",
                    "path": request.url.path
                }
            )
        finally:
            # Always release queue slot
            await request_queue.release()
