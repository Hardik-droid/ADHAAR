import axios from 'axios'
import { API_BASE_URL } from './config'

// Create optimized axios instance with production-ready settings
const axiosInstance = axios.create({
  baseURL: API_BASE_URL,
  // Many analysis endpoints can take >30s on large CSVs. Keep frontend timeout aligned with backend.
  timeout: 60000,
  headers: { 'Connection': 'keep-alive', 'Content-Type': 'application/json' },
  maxRedirects: 5,
  validateStatus: (s) => s >= 200 && s < 500
})

// Request interceptor
axiosInstance.interceptors.request.use(
  (config) => {
    return config
  },
  (error) => {
    return Promise.reject(error)
  }
)

// Response interceptor with retry logic and exponential backoff
axiosInstance.interceptors.response.use(
  (response) => response,
  async (error) => {
    if (!error || !error.config) return Promise.reject(error)
    const originalRequest = error.config

    // Retry logic for network errors (skip if _noRetry)
    if (originalRequest._noRetry) return Promise.reject(error)
    if (!originalRequest._retry && (
      error.code === 'ECONNABORTED' || 
      error.code === 'ERR_NETWORK' ||
      error.code === 'ECONNREFUSED' ||
      !error.response
    )) {
      originalRequest._retry = true
      
      // Exponential backoff: 1s, 2s, 4s
      const delay = Math.min(1000 * Math.pow(2, originalRequest._retryCount || 0), 8000)
      originalRequest._retryCount = (originalRequest._retryCount || 0) + 1
      
      if (originalRequest._retryCount <= 3) {
        await new Promise(resolve => setTimeout(resolve, delay))
        return axiosInstance(originalRequest)
      }
    }
    
    return Promise.reject(error)
  }
)

export default axiosInstance
