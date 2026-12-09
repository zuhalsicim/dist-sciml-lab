package queue

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"sync"
	"time"
)

// SchemaVersion is the manifest schema version shared with Python and MLflow.
const SchemaVersion = "1.0"

// RequiredMetricKeys lists the numerical verification keys required in a valid manifest.
var RequiredMetricKeys = []string{
	"ddp_val_mse",
	"max_rank_param_diff",
	"jax_sharded_max_diff",
	"dask_max_diff",
}

// Manifest matches the JSON payload produced by dist_sciml_lab.run_verification
// and archived inside the MLflow tracking store.
type Manifest struct {
	SchemaVersion       string             `json:"schema_version"`
	GeneratedAtUTC      string             `json:"generated_at_utc"`
	ExperimentName      string             `json:"experiment_name"`
	MLflowRunID         string             `json:"mlflow_run_id"`
	VerificationMetrics map[string]float64 `json:"verification_metrics"`
	Jobs                []ExperimentJob    `json:"jobs"`
}

// ExperimentJob describes one scientific workload unit dispatched by the worker pool.
type ExperimentJob struct {
	ID         string         `json:"id"`
	Stage      string         `json:"stage"`
	Priority   int            `json:"priority"`
	MaxRetries int            `json:"max_retries"`
	TimeoutMS  int            `json:"timeout_ms"`
	Parameters map[string]any `json:"parameters,omitempty"`
}

// JobResult records the outcome of running an ExperimentJob.
type JobResult struct {
	JobID      string         `json:"job_id"`
	Stage      string         `json:"stage"`
	Status     string         `json:"status"`
	Attempts   int            `json:"attempts"`
	BackoffsMS []int64        `json:"backoffs_ms,omitempty"`
	DurationMS int64          `json:"duration_ms"`
	Output     map[string]any `json:"output,omitempty"`
	Error      string         `json:"error,omitempty"`
}

// RunSummary aggregates outcomes across all jobs in a dispatch run.
type RunSummary struct {
	ExperimentName string      `json:"experiment_name"`
	MLflowRunID    string      `json:"mlflow_run_id"`
	TotalJobs      int         `json:"total_jobs"`
	Succeeded      int         `json:"succeeded"`
	Failed         int         `json:"failed"`
	Results        []JobResult `json:"results"`
}

// Executor executes one attempt of an ExperimentJob under a bounded context.
type Executor func(ctx context.Context, job ExperimentJob, attempt int) (map[string]any, error)

// SleepFunc waits for a backoff duration or returns early when ctx is canceled.
type SleepFunc func(ctx context.Context, d time.Duration) error

// WorkerPool dispatches jobs concurrently across a fixed pool of goroutines
// with per-job timeouts and deterministic exponential retry backoff.
type WorkerPool struct {
	Workers        int
	BaseBackoff    time.Duration
	DefaultTimeout time.Duration
	SleepFn        SleepFunc
}

// LoadManifest reads and validates a JSON experiment manifest from disk.
func LoadManifest(path string) (*Manifest, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read manifest %q: %w", path, err)
	}
	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("parse manifest %q: %w", path, err)
	}
	if err := ValidateManifest(&m); err != nil {
		return nil, fmt.Errorf("validate manifest %q: %w", path, err)
	}
	return &m, nil
}

// ValidateManifest enforces the shared Python/MLflow/Go manifest contract.
func ValidateManifest(m *Manifest) error {
	if m == nil {
		return errors.New("manifest is nil")
	}
	if m.SchemaVersion != SchemaVersion {
		return fmt.Errorf("unsupported schema_version %q (expected %q)", m.SchemaVersion, SchemaVersion)
	}
	if m.ExperimentName == "" {
		return errors.New("experiment_name must be non-empty")
	}
	if m.MLflowRunID == "" {
		return errors.New("mlflow_run_id must be non-empty")
	}
	if len(m.Jobs) == 0 {
		return errors.New("jobs list must be non-empty")
	}
	for _, key := range RequiredMetricKeys {
		val, ok := m.VerificationMetrics[key]
		if !ok {
			return fmt.Errorf("missing required verification metric %q", key)
		}
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return fmt.Errorf("verification metric %q must be finite", key)
		}
	}

	seen := make(map[string]struct{}, len(m.Jobs))
	for i, job := range m.Jobs {
		if job.ID == "" {
			return fmt.Errorf("job at index %d has empty id", i)
		}
		if _, dup := seen[job.ID]; dup {
			return fmt.Errorf("duplicate job id %q", job.ID)
		}
		seen[job.ID] = struct{}{}

		if job.Stage == "" {
			return fmt.Errorf("job %q has empty stage", job.ID)
		}
		if job.MaxRetries < 0 {
			return fmt.Errorf("job %q has negative max_retries %d", job.ID, job.MaxRetries)
		}
		if job.TimeoutMS <= 0 {
			return fmt.Errorf("job %q has non-positive timeout_ms %d", job.ID, job.TimeoutMS)
		}
	}
	return nil
}

// BackoffDuration returns the deterministic exponential backoff for a 1-based failed attempt.
func BackoffDuration(base time.Duration, attempt int) time.Duration {
	if base <= 0 || attempt <= 0 {
		return 0
	}
	shift := attempt - 1
	if shift > 10 {
		shift = 10
	}
	return base * time.Duration(1<<shift)
}

func defaultSleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

// Dispatch runs all jobs concurrently across the worker pool and returns results
// ordered deterministically by job ID.
func (p *WorkerPool) Dispatch(ctx context.Context, jobs []ExperimentJob, exec Executor) ([]JobResult, error) {
	if exec == nil {
		return nil, errors.New("executor must not be nil")
	}
	workers := p.Workers
	if workers <= 0 {
		workers = 1
	}
	sleepFn := p.SleepFn
	if sleepFn == nil {
		sleepFn = defaultSleep
	}
	defaultTimeout := p.DefaultTimeout
	if defaultTimeout <= 0 {
		defaultTimeout = 5 * time.Second
	}

	ordered := make([]ExperimentJob, len(jobs))
	copy(ordered, jobs)
	sort.SliceStable(ordered, func(i, j int) bool {
		if ordered[i].Priority != ordered[j].Priority {
			return ordered[i].Priority < ordered[j].Priority
		}
		return ordered[i].ID < ordered[j].ID
	})

	jobCh := make(chan ExperimentJob, len(ordered))
	resCh := make(chan JobResult, len(ordered))

	for _, job := range ordered {
		jobCh <- job
	}
	close(jobCh)

	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for job := range jobCh {
				resCh <- p.runOne(ctx, job, defaultTimeout, sleepFn, exec)
			}
		}()
	}

	wg.Wait()
	close(resCh)

	results := make([]JobResult, 0, len(ordered))
	for res := range resCh {
		results = append(results, res)
	}
	sort.Slice(results, func(i, j int) bool {
		return results[i].JobID < results[j].JobID
	})
	return results, nil
}

func (p *WorkerPool) runOne(
	ctx context.Context,
	job ExperimentJob,
	defaultTimeout time.Duration,
	sleepFn SleepFunc,
	exec Executor,
) JobResult {
	start := time.Now()
	timeout := time.Duration(job.TimeoutMS) * time.Millisecond
	if timeout <= 0 {
		timeout = defaultTimeout
	}

	maxAttempts := job.MaxRetries + 1
	var backoffs []int64
	var lastErr error

	for attempt := 1; attempt <= maxAttempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return JobResult{
				JobID:      job.ID,
				Stage:      job.Stage,
				Status:     "canceled",
				Attempts:   attempt - 1,
				BackoffsMS: backoffs,
				DurationMS: time.Since(start).Milliseconds(),
				Error:      err.Error(),
			}
		}

		attemptCtx, cancel := context.WithTimeout(ctx, timeout)
		output, err := exec(attemptCtx, job, attempt)
		cancel()

		if err == nil {
			return JobResult{
				JobID:      job.ID,
				Stage:      job.Stage,
				Status:     "succeeded",
				Attempts:   attempt,
				BackoffsMS: backoffs,
				DurationMS: time.Since(start).Milliseconds(),
				Output:     output,
			}
		}
		lastErr = err

		if attempt < maxAttempts {
			delay := BackoffDuration(p.BaseBackoff, attempt)
			backoffs = append(backoffs, delay.Milliseconds())
			if sleepErr := sleepFn(ctx, delay); sleepErr != nil {
				return JobResult{
					JobID:      job.ID,
					Stage:      job.Stage,
					Status:     "canceled",
					Attempts:   attempt,
					BackoffsMS: backoffs,
					DurationMS: time.Since(start).Milliseconds(),
					Error:      sleepErr.Error(),
				}
			}
		}
	}

	return JobResult{
		JobID:      job.ID,
		Stage:      job.Stage,
		Status:     "failed",
		Attempts:   maxAttempts,
		BackoffsMS: backoffs,
		DurationMS: time.Since(start).Milliseconds(),
		Error:      lastErr.Error(),
	}
}

// Summarize builds a RunSummary from a manifest and its execution results.
func Summarize(m *Manifest, results []JobResult) RunSummary {
	summary := RunSummary{
		ExperimentName: m.ExperimentName,
		MLflowRunID:    m.MLflowRunID,
		TotalJobs:      len(results),
		Results:        results,
	}
	for _, r := range results {
		if r.Status == "succeeded" {
			summary.Succeeded++
		} else {
			summary.Failed++
		}
	}
	return summary
}
