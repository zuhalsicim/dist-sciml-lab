package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/zuhalsicim/dist-sciml-lab/go-dispatcher/internal/queue"
)

func main() {
	manifestPath := flag.String("manifest", "../results/dispatch_manifest.json", "Path to the JSON experiment manifest")
	workers := flag.Int("workers", 4, "Number of concurrent worker goroutines")
	backoff := flag.Duration("backoff", 25*time.Millisecond, "Base exponential retry backoff")
	timeout := flag.Duration("timeout", 10*time.Second, "Overall dispatch timeout")
	verifyOnly := flag.Bool("verify-only", false, "Validate manifest schema without dispatching jobs")
	flag.Parse()

	manifest, err := queue.LoadManifest(*manifestPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "manifest error: %v\n", err)
		os.Exit(1)
	}

	if *verifyOnly {
		fmt.Printf("manifest valid: experiment=%s run_id=%s jobs=%d\n",
			manifest.ExperimentName, manifest.MLflowRunID, len(manifest.Jobs))
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()

	pool := &queue.WorkerPool{
		Workers:     *workers,
		BaseBackoff: *backoff,
	}

	results, err := pool.Dispatch(ctx, manifest.Jobs, func(jobCtx context.Context, job queue.ExperimentJob, attempt int) (map[string]any, error) {
		select {
		case <-jobCtx.Done():
			return nil, jobCtx.Err()
		default:
			return map[string]any{
				"stage":        job.Stage,
				"verified":     true,
				"attempt":      attempt,
				"param_fields": len(job.Parameters),
			}, nil
		}
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "dispatch error: %v\n", err)
		os.Exit(1)
	}

	summary := queue.Summarize(manifest, results)
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(summary); err != nil {
		fmt.Fprintf(os.Stderr, "encode error: %v\n", err)
		os.Exit(1)
	}
	if summary.Failed > 0 {
		os.Exit(1)
	}
}
