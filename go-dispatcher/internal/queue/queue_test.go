package queue

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestWorkerPoolConcurrentExecution(t *testing.T) {
	const totalJobs = 24
	jobs := make([]ExperimentJob, 0, totalJobs)
	for i := range totalJobs {
		jobs = append(jobs, ExperimentJob{
			ID:         fmt.Sprintf("job-%02d", i),
			Stage:      "dask_sweep",
			Priority:   i % 3,
			MaxRetries: 1,
			TimeoutMS:  500,
		})
	}

	var executed atomic.Int64
	pool := &WorkerPool{
		Workers:     4,
		BaseBackoff: 5 * time.Millisecond,
	}

	results, err := pool.Dispatch(context.Background(), jobs, func(ctx context.Context, job ExperimentJob, attempt int) (map[string]any, error) {
		executed.Add(1)
		return map[string]any{"job": job.ID, "attempt": attempt}, nil
	})
	if err != nil {
		t.Fatalf("Dispatch returned error: %v", err)
	}
	if executed.Load() != totalJobs {
		t.Fatalf("expected %d executions, got %d", totalJobs, executed.Load())
	}
	if len(results) != totalJobs {
		t.Fatalf("expected %d results, got %d", totalJobs, len(results))
	}
	for i, res := range results {
		expectedID := fmt.Sprintf("job-%02d", i)
		if res.JobID != expectedID {
			t.Fatalf("result %d expected id %s, got %s", i, expectedID, res.JobID)
		}
		if res.Status != "succeeded" || res.Attempts != 1 {
			t.Fatalf("unexpected result for %s: %+v", res.JobID, res)
		}
	}
}

func TestWorkerPoolDeterministicRetryBackoff(t *testing.T) {
	var mu sync.Mutex
	var recordedDelays []time.Duration

	pool := &WorkerPool{
		Workers:     2,
		BaseBackoff: 10 * time.Millisecond,
		SleepFn: func(ctx context.Context, d time.Duration) error {
			mu.Lock()
			recordedDelays = append(recordedDelays, d)
			mu.Unlock()
			return nil
		},
	}

	jobs := []ExperimentJob{
		{
			ID:         "transient-job",
			Stage:      "ddp",
			Priority:   1,
			MaxRetries: 3,
			TimeoutMS:  500,
		},
	}

	results, err := pool.Dispatch(context.Background(), jobs, func(ctx context.Context, job ExperimentJob, attempt int) (map[string]any, error) {
		if attempt < 3 {
			return nil, fmt.Errorf("transient failure on attempt %d", attempt)
		}
		return map[string]any{"recovered": true}, nil
	})
	if err != nil {
		t.Fatalf("Dispatch returned error: %v", err)
	}
	if len(results) != 1 {
		t.Fatalf("expected 1 result, got %d", len(results))
	}
	res := results[0]
	if res.Status != "succeeded" || res.Attempts != 3 {
		t.Fatalf("expected succeeded after 3 attempts, got %+v", res)
	}

	expected := []time.Duration{10 * time.Millisecond, 20 * time.Millisecond}
	if len(recordedDelays) != len(expected) {
		t.Fatalf("expected %d backoffs, got %v", len(expected), recordedDelays)
	}
	for i := range expected {
		if recordedDelays[i] != expected[i] {
			t.Fatalf("backoff %d expected %v, got %v", i, expected[i], recordedDelays[i])
		}
	}
}

func TestWorkerPoolExhaustedRetries(t *testing.T) {
	pool := &WorkerPool{
		Workers:     2,
		BaseBackoff: time.Millisecond,
		SleepFn: func(ctx context.Context, d time.Duration) error {
			return nil
		},
	}

	jobs := []ExperimentJob{
		{
			ID:         "always-fail",
			Stage:      "jax_sharding",
			Priority:   1,
			MaxRetries: 2,
			TimeoutMS:  200,
		},
	}

	results, err := pool.Dispatch(context.Background(), jobs, func(ctx context.Context, job ExperimentJob, attempt int) (map[string]any, error) {
		return nil, errors.New("permanent numerical divergence")
	})
	if err != nil {
		t.Fatalf("Dispatch returned error: %v", err)
	}
	res := results[0]
	if res.Status != "failed" || res.Attempts != 3 {
		t.Fatalf("expected failed after 3 attempts, got %+v", res)
	}
	if len(res.BackoffsMS) != 2 {
		t.Fatalf("expected 2 backoff intervals, got %v", res.BackoffsMS)
	}
}

func TestWorkerPoolPerJobTimeout(t *testing.T) {
	pool := &WorkerPool{
		Workers:     2,
		BaseBackoff: 5 * time.Millisecond,
	}

	jobs := []ExperimentJob{
		{
			ID:         "slow-job",
			Stage:      "ddp",
			Priority:   1,
			MaxRetries: 0,
			TimeoutMS:  30,
		},
	}

	results, err := pool.Dispatch(context.Background(), jobs, func(ctx context.Context, job ExperimentJob, attempt int) (map[string]any, error) {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(500 * time.Millisecond):
			return map[string]any{"done": true}, nil
		}
	})
	if err != nil {
		t.Fatalf("Dispatch returned error: %v", err)
	}
	if results[0].Status != "failed" {
		t.Fatalf("expected timeout failure, got %+v", results[0])
	}
	if results[0].Error != context.DeadlineExceeded.Error() {
		t.Fatalf("expected deadline exceeded error, got %q", results[0].Error)
	}
}

func TestWorkerPoolParentCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	pool := &WorkerPool{
		Workers:     2,
		BaseBackoff: 50 * time.Millisecond,
	}

	jobs := []ExperimentJob{
		{ID: "cancel-a", Stage: "dask_sweep", Priority: 1, MaxRetries: 3, TimeoutMS: 500},
		{ID: "cancel-b", Stage: "dask_sweep", Priority: 2, MaxRetries: 3, TimeoutMS: 500},
	}

	results, err := pool.Dispatch(ctx, jobs, func(attemptCtx context.Context, job ExperimentJob, attempt int) (map[string]any, error) {
		cancel()
		return nil, errors.New("trigger retry after cancel")
	})
	if err != nil {
		t.Fatalf("Dispatch returned error: %v", err)
	}
	for _, res := range results {
		if res.Status != "canceled" {
			t.Fatalf("expected canceled status for %s, got %+v", res.JobID, res)
		}
	}
}

func TestValidateManifestRejectsInvalidPayloads(t *testing.T) {
	valid := &Manifest{
		SchemaVersion:  SchemaVersion,
		ExperimentName: "dist-sciml-verification",
		MLflowRunID:    "run-123",
		VerificationMetrics: map[string]float64{
			"ddp_val_mse":          0.001,
			"max_rank_param_diff":  0.0,
			"jax_sharded_max_diff": 0.0,
			"dask_max_diff":        0.0,
		},
		Jobs: []ExperimentJob{
			{ID: "j1", Stage: "ddp", Priority: 1, MaxRetries: 1, TimeoutMS: 1000},
		},
	}
	if err := ValidateManifest(valid); err != nil {
		t.Fatalf("expected valid manifest to pass, got %v", err)
	}

	badSchema := *valid
	badSchema.SchemaVersion = "9.9"
	if err := ValidateManifest(&badSchema); err == nil {
		t.Fatal("expected unsupported schema_version to fail validation")
	}

	missingMetric := *valid
	missingMetric.VerificationMetrics = map[string]float64{"ddp_val_mse": 0.001}
	if err := ValidateManifest(&missingMetric); err == nil {
		t.Fatal("expected missing required metric to fail validation")
	}

	dupJobs := *valid
	dupJobs.Jobs = []ExperimentJob{
		{ID: "dup", Stage: "ddp", Priority: 1, MaxRetries: 0, TimeoutMS: 500},
		{ID: "dup", Stage: "jax_sharding", Priority: 2, MaxRetries: 0, TimeoutMS: 500},
	}
	if err := ValidateManifest(&dupJobs); err == nil {
		t.Fatal("expected duplicate job IDs to fail validation")
	}
}

func TestLoadCommittedVerificationManifest(t *testing.T) {
	manifestPath := filepath.Join("..", "..", "..", "results", "dispatch_manifest.json")
	m, err := LoadManifest(manifestPath)
	if err != nil {
		t.Fatalf("failed to load committed Python manifest %s: %v", manifestPath, err)
	}
	if m.VerificationMetrics["max_rank_param_diff"] != 0.0 {
		t.Fatalf("expected zero rank parameter drift, got %v", m.VerificationMetrics["max_rank_param_diff"])
	}
	if m.VerificationMetrics["jax_sharded_max_diff"] >= 1e-6 {
		t.Fatalf("expected jax_sharded_max_diff < 1e-6, got %v", m.VerificationMetrics["jax_sharded_max_diff"])
	}
}
