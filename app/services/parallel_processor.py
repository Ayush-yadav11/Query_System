"""
Parallel processing service for concurrent operations with resource management
"""

import asyncio
import time
from typing import List, Dict, Any, Optional, Tuple, Callable, TypeVar, Generic
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
import threading
from contextlib import asynccontextmanager

from ..core.config import settings
from ..core.logging import logger

T = TypeVar('T')
R = TypeVar('R')

class ProcessingMode(Enum):
    """Processing mode for different types of operations"""
    ASYNC_CONCURRENT = "async_concurrent"  # Pure async operations
    THREAD_POOL = "thread_pool"  # I/O bound operations
    PROCESS_POOL = "process_pool"  # CPU bound operations

@dataclass
class ResourceLimits:
    """Resource limits for parallel processing"""
    max_concurrent_tasks: int = 10
    max_thread_workers: int = 4
    max_process_workers: int = 2
    memory_limit_mb: int = 1024
    timeout_seconds: int = 300

@dataclass
class ProcessingResult(Generic[T]):
    """Result of parallel processing operation"""
    success: bool
    result: Optional[T]
    error: Optional[str]
    processing_time: float
    task_id: str

@dataclass
class BatchProcessingStats:
    """Statistics for batch processing operations"""
    total_tasks: int
    successful_tasks: int
    failed_tasks: int
    total_processing_time: float
    average_task_time: float
    max_task_time: float
    min_task_time: float
    throughput_per_second: float

class ResourceManager:
    """Manages system resources for parallel processing"""
    
    def __init__(self, limits: ResourceLimits):
        self.limits = limits
        self._active_tasks = 0
        self._task_lock = threading.Lock()
        self._memory_usage = 0
        self._memory_lock = threading.Lock()
        
    @asynccontextmanager
    async def acquire_task_slot(self):
        """Acquire a task slot with resource management"""
        # Wait for available slot
        while self._active_tasks >= self.limits.max_concurrent_tasks:
            await asyncio.sleep(0.1)
        
        with self._task_lock:
            self._active_tasks += 1
        
        try:
            yield
        finally:
            with self._task_lock:
                self._active_tasks -= 1
    
    def check_memory_usage(self) -> bool:
        """Check if memory usage is within limits"""
        # Simplified memory check - in production, use psutil
        return self._memory_usage < self.limits.memory_limit_mb * 1024 * 1024
    
    def get_resource_status(self) -> Dict[str, Any]:
        """Get current resource usage status"""
        return {
            "active_tasks": self._active_tasks,
            "max_concurrent_tasks": self.limits.max_concurrent_tasks,
            "memory_usage_mb": self._memory_usage / (1024 * 1024),
            "memory_limit_mb": self.limits.memory_limit_mb,
            "utilization_percent": (self._active_tasks / self.limits.max_concurrent_tasks) * 100
        }

class ParallelProcessor:
    """Service for parallel processing with resource management"""
    
    def __init__(self, resource_limits: Optional[ResourceLimits] = None):
        self.resource_limits = resource_limits or ResourceLimits()
        self.resource_manager = ResourceManager(self.resource_limits)
        
        # Initialize thread and process pools
        self.thread_executor = ThreadPoolExecutor(
            max_workers=self.resource_limits.max_thread_workers,
            thread_name_prefix="parallel_processor"
        )
        self.process_executor = ProcessPoolExecutor(
            max_workers=self.resource_limits.max_process_workers
        )
        
        logger.info(f"Initialized ParallelProcessor with limits: {self.resource_limits}")
    
    async def process_batch_async(
        self,
        items: List[T],
        processor_func: Callable[[T], R],
        mode: ProcessingMode = ProcessingMode.ASYNC_CONCURRENT,
        batch_size: Optional[int] = None,
        timeout: Optional[int] = None
    ) -> Tuple[List[ProcessingResult[R]], BatchProcessingStats]:
        """
        Process a batch of items in parallel with resource management
        
        Args:
            items: List of items to process
            processor_func: Function to process each item
            mode: Processing mode (async, thread pool, or process pool)
            batch_size: Size of sub-batches for processing
            timeout: Timeout for individual tasks
            
        Returns:
            Tuple of (results, processing_stats)
        """
        start_time = time.time()
        batch_size = batch_size or min(len(items), self.resource_limits.max_concurrent_tasks)
        timeout = timeout or self.resource_limits.timeout_seconds
        
        logger.info(f"Starting batch processing: {len(items)} items, mode: {mode.value}, batch_size: {batch_size}")
        
        # Process items in batches to manage resource usage
        all_results = []
        task_times = []
        
        for i in range(0, len(items), batch_size):
            batch_items = items[i:i + batch_size]
            batch_results = await self._process_batch_chunk(
                batch_items, processor_func, mode, timeout
            )
            
            all_results.extend(batch_results)
            task_times.extend([r.processing_time for r in batch_results])
            
            # Small delay between batches to prevent resource exhaustion
            if i + batch_size < len(items):
                await asyncio.sleep(0.1)
        
        # Calculate statistics
        total_time = time.time() - start_time
        successful_results = [r for r in all_results if r.success]
        failed_results = [r for r in all_results if not r.success]
        
        stats = BatchProcessingStats(
            total_tasks=len(items),
            successful_tasks=len(successful_results),
            failed_tasks=len(failed_results),
            total_processing_time=total_time,
            average_task_time=sum(task_times) / len(task_times) if task_times else 0,
            max_task_time=max(task_times) if task_times else 0,
            min_task_time=min(task_times) if task_times else 0,
            throughput_per_second=len(items) / total_time if total_time > 0 else 0
        )
        
        logger.info(f"Batch processing completed: {stats.successful_tasks}/{stats.total_tasks} successful, "
                   f"{stats.total_processing_time:.2f}s total, {stats.throughput_per_second:.2f} items/sec")
        
        return all_results, stats
    
    async def _process_batch_chunk(
        self,
        items: List[T],
        processor_func: Callable[[T], R],
        mode: ProcessingMode,
        timeout: int
    ) -> List[ProcessingResult[R]]:
        """Process a chunk of items based on the specified mode"""
        
        if mode == ProcessingMode.ASYNC_CONCURRENT:
            return await self._process_async_concurrent(items, processor_func, timeout)
        elif mode == ProcessingMode.THREAD_POOL:
            return await self._process_thread_pool(items, processor_func, timeout)
        elif mode == ProcessingMode.PROCESS_POOL:
            return await self._process_process_pool(items, processor_func, timeout)
        else:
            raise ValueError(f"Unsupported processing mode: {mode}")
    
    async def _process_async_concurrent(
        self,
        items: List[T],
        processor_func: Callable[[T], R],
        timeout: int
    ) -> List[ProcessingResult[R]]:
        """Process items using async concurrency"""
        
        async def process_single_item(item: T, task_id: str) -> ProcessingResult[R]:
            async with self.resource_manager.acquire_task_slot():
                start_time = time.time()
                try:
                    # If processor_func is not async, wrap it
                    if asyncio.iscoroutinefunction(processor_func):
                        result = await asyncio.wait_for(processor_func(item), timeout=timeout)
                    else:
                        # Run sync function in thread pool to avoid blocking
                        loop = asyncio.get_event_loop()
                        result = await asyncio.wait_for(
                            loop.run_in_executor(self.thread_executor, processor_func, item),
                            timeout=timeout
                        )
                    
                    processing_time = time.time() - start_time
                    return ProcessingResult(
                        success=True,
                        result=result,
                        error=None,
                        processing_time=processing_time,
                        task_id=task_id
                    )
                    
                except asyncio.TimeoutError:
                    processing_time = time.time() - start_time
                    return ProcessingResult(
                        success=False,
                        result=None,
                        error=f"Task timed out after {timeout} seconds",
                        processing_time=processing_time,
                        task_id=task_id
                    )
                except Exception as e:
                    processing_time = time.time() - start_time
                    return ProcessingResult(
                        success=False,
                        result=None,
                        error=str(e),
                        processing_time=processing_time,
                        task_id=task_id
                    )
        
        # Create tasks for all items
        tasks = [
            process_single_item(item, f"async_{i}")
            for i, item in enumerate(items)
        ]
        
        # Execute all tasks concurrently
        results = await asyncio.gather(*tasks, return_exceptions=False)
        return results
    
    async def _process_thread_pool(
        self,
        items: List[T],
        processor_func: Callable[[T], R],
        timeout: int
    ) -> List[ProcessingResult[R]]:
        """Process items using thread pool executor"""
        
        def process_with_error_handling(item: T, task_id: str) -> ProcessingResult[R]:
            start_time = time.time()
            try:
                result = processor_func(item)
                processing_time = time.time() - start_time
                return ProcessingResult(
                    success=True,
                    result=result,
                    error=None,
                    processing_time=processing_time,
                    task_id=task_id
                )
            except Exception as e:
                processing_time = time.time() - start_time
                return ProcessingResult(
                    success=False,
                    result=None,
                    error=str(e),
                    processing_time=processing_time,
                    task_id=task_id
                )
        
        # Submit tasks to thread pool
        loop = asyncio.get_event_loop()
        futures = [
            loop.run_in_executor(
                self.thread_executor,
                process_with_error_handling,
                item,
                f"thread_{i}"
            )
            for i, item in enumerate(items)
        ]
        
        # Wait for all tasks with timeout
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*futures),
                timeout=timeout * len(items)  # Total timeout for all tasks
            )
            return results
        except asyncio.TimeoutError:
            # Handle timeout by cancelling remaining tasks
            for future in futures:
                if not future.done():
                    future.cancel()
            
            # Return partial results
            completed_results = []
            for i, future in enumerate(futures):
                if future.done() and not future.cancelled():
                    try:
                        completed_results.append(future.result())
                    except Exception as e:
                        completed_results.append(ProcessingResult(
                            success=False,
                            result=None,
                            error=str(e),
                            processing_time=0,
                            task_id=f"thread_{i}"
                        ))
                else:
                    completed_results.append(ProcessingResult(
                        success=False,
                        result=None,
                        error="Task cancelled due to timeout",
                        processing_time=0,
                        task_id=f"thread_{i}"
                    ))
            
            return completed_results
    
    async def _process_process_pool(
        self,
        items: List[T],
        processor_func: Callable[[T], R],
        timeout: int
    ) -> List[ProcessingResult[R]]:
        """Process items using process pool executor"""
        
        # Note: Process pool requires picklable functions and data
        # This is mainly for CPU-intensive tasks
        
        def process_with_error_handling(args: Tuple[T, str]) -> ProcessingResult[R]:
            item, task_id = args
            start_time = time.time()
            try:
                result = processor_func(item)
                processing_time = time.time() - start_time
                return ProcessingResult(
                    success=True,
                    result=result,
                    error=None,
                    processing_time=processing_time,
                    task_id=task_id
                )
            except Exception as e:
                processing_time = time.time() - start_time
                return ProcessingResult(
                    success=False,
                    result=None,
                    error=str(e),
                    processing_time=processing_time,
                    task_id=task_id
                )
        
        # Prepare arguments for process pool
        args_list = [(item, f"process_{i}") for i, item in enumerate(items)]
        
        # Submit tasks to process pool
        loop = asyncio.get_event_loop()
        try:
            results = await asyncio.wait_for(
                loop.run_in_executor(
                    self.process_executor,
                    lambda: list(map(process_with_error_handling, args_list))
                ),
                timeout=timeout * len(items)
            )
            return results
        except asyncio.TimeoutError:
            return [
                ProcessingResult(
                    success=False,
                    result=None,
                    error="Process pool task timed out",
                    processing_time=0,
                    task_id=f"process_{i}"
                )
                for i in range(len(items))
            ]
    
    async def process_questions_parallel(
        self,
        questions: List[str],
        context_chunks_list: List[List[Dict[str, Any]]],
        llm_processor: Callable[[str, List[Dict[str, Any]]], Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], BatchProcessingStats]:
        """
        Process multiple questions in parallel with their respective context chunks
        
        Args:
            questions: List of questions to process
            context_chunks_list: List of context chunks for each question
            llm_processor: Function to process question with context
            
        Returns:
            Tuple of (answers, processing_stats)
        """
        # Combine questions with their context chunks
        question_context_pairs = list(zip(questions, context_chunks_list))
        
        # Define processor function that unpacks the tuple
        async def process_question_context(pair: Tuple[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
            question, context_chunks = pair
            return await llm_processor(question, context_chunks)
        
        # Process in parallel
        results, stats = await self.process_batch_async(
            question_context_pairs,
            process_question_context,
            mode=ProcessingMode.ASYNC_CONCURRENT,
            batch_size=min(len(questions), 5)  # Limit concurrent LLM calls
        )
        
        # Extract successful results
        answers = []
        for result in results:
            if result.success:
                answers.append(result.result)
            else:
                # Create error response for failed questions
                answers.append({
                    "answer": "Failed to process question",
                    "error": result.error,
                    "confidence_score": 0.0,
                    "processing_time": result.processing_time
                })
        
        return answers, stats
    
    async def generate_embeddings_parallel(
        self,
        texts: List[str],
        embedding_generator: Callable[[List[str]], List[List[float]]],
        batch_size: int = 20
    ) -> Tuple[List[List[float]], BatchProcessingStats]:
        """
        Generate embeddings for texts in parallel batches
        
        Args:
            texts: List of texts to embed
            embedding_generator: Function to generate embeddings
            batch_size: Size of batches for embedding generation
            
        Returns:
            Tuple of (embeddings, processing_stats)
        """
        # Split texts into batches
        text_batches = [
            texts[i:i + batch_size]
            for i in range(0, len(texts), batch_size)
        ]
        
        # Process batches in parallel
        results, stats = await self.process_batch_async(
            text_batches,
            embedding_generator,
            mode=ProcessingMode.ASYNC_CONCURRENT,
            batch_size=min(len(text_batches), 3)  # Limit concurrent API calls
        )
        
        # Flatten results
        all_embeddings = []
        for result in results:
            if result.success and result.result:
                all_embeddings.extend(result.result)
            else:
                # Add placeholder embeddings for failed batches
                batch_size_actual = len(text_batches[results.index(result)])
                all_embeddings.extend([[0.0] * 1536] * batch_size_actual)  # OpenAI embedding dimension
        
        return all_embeddings, stats
    
    def get_resource_status(self) -> Dict[str, Any]:
        """Get current resource usage status"""
        return self.resource_manager.get_resource_status()
    
    def cleanup(self):
        """Cleanup resources"""
        self.thread_executor.shutdown(wait=True)
        self.process_executor.shutdown(wait=True)
        logger.info("ParallelProcessor resources cleaned up")

# Global instance
parallel_processor = ParallelProcessor()