//! The scan owns the permission check and runs until the scene worker has
//! applied its last batch. The displayed map can outlive any of these states.
use crate::{
    defer_drop,
    permission::{self, Access},
    platform, render_trace_enabled,
    scan::{self, ScanBatch, ScanProgress, ScanResult, ScanStreamEvent},
    worker::WorkId,
};
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    time::Instant,
};

const DISCONNECTED: &str = "扫描任务意外结束，请重新扫描。";

#[derive(Default)]
pub(super) enum ScanState {
    #[default]
    Unverified,
    Denied,
    Checking(Receiver<Access>),
    Idle,
    Running(ScanJob),
    Stopping(ScanJob),
    Drawing {
        work: WorkId,
        trace_start: Option<Instant>,
    },
}

pub(super) struct ScanJob {
    cancel: Arc<AtomicBool>,
    progress: Arc<Mutex<ScanProgress>>,
    source: Source,
    trace_start: Option<Instant>,
}

enum Source {
    Initial {
        events: Receiver<ScanStreamEvent>,
        phase: StreamPhase,
    },
    Rescan(Receiver<Result<ScanResult, String>>),
}

enum StreamPhase {
    AwaitingStart,
    FirstBatch(StreamRoot),
    SubsequentBatches,
}

pub(super) struct StreamRoot {
    pub root: PathBuf,
    pub real_root: PathBuf,
    pub identity: scan::FileIdentity,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchKind {
    Preview,
    Final,
}

pub(super) enum ScanUpdate {
    Stream {
        start: Option<StreamRoot>,
        batch: ScanBatch,
        kind: BatchKind,
    },
    Full(ScanResult),
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ScanInterruption {
    Cancelled,
    Failed(String),
    WorkerDisconnected,
}

impl ScanState {
    pub fn access(&self) -> Access {
        match self {
            Self::Unverified | Self::Checking(_) => Access::Unverified,
            Self::Denied => Access::Denied,
            Self::Idle | Self::Running(_) | Self::Stopping(_) | Self::Drawing { .. } => {
                Access::Granted
            }
        }
    }

    pub fn check(&mut self) {
        let (tx, rx) = mpsc::channel();
        *self = Self::Checking(rx);
        std::thread::spawn(move || {
            let _ = tx.send(permission::check());
        });
    }

    /// Only the transition out of Checking can trigger an automatic scan.
    pub fn poll_permission(&mut self) -> bool {
        let Self::Checking(rx) = self else {
            return false;
        };
        *self = match rx.try_recv() {
            Ok(Access::Granted) => Self::Idle,
            Ok(Access::Denied) => Self::Denied,
            Ok(Access::Unverified) | Err(TryRecvError::Disconnected) => Self::Unverified,
            Err(TryRecvError::Empty) => return false,
        };
        matches!(self, Self::Idle)
    }

    pub fn launch(&mut self, initial: bool, wake: Arc<dyn Fn() + Send + Sync>) {
        if !matches!(self, Self::Idle) {
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(Mutex::new(ScanProgress::default()));
        let (signal, stats) = (cancel.clone(), progress.clone());
        let trace_start = (initial && render_trace_enabled()).then(Instant::now);
        let source = if initial {
            let (tx, events) = mpsc::channel();
            std::thread::spawn(move || {
                // Finished and Failed are mutually exclusive terminal events
                // on the same FIFO as Started and all preceding batches.
                if let Err(error) = platform::scan_root().and_then(|root| {
                    scan::scan_streaming(root, signal, stats, tx.clone(), wake.clone())
                }) {
                    let _ = tx.send(ScanStreamEvent::Failed(error));
                    wake();
                }
            });
            Source::Initial {
                events,
                phase: StreamPhase::AwaitingStart,
            }
        } else {
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                let result = platform::scan_root().and_then(|root| scan::scan(root, signal, stats));
                let _ = tx.send(result);
                wake();
            });
            Source::Rescan(rx)
        };
        *self = Self::Running(ScanJob {
            cancel,
            progress,
            source,
            trace_start,
        });
    }

    pub fn stop(&mut self) {
        *self = match std::mem::take(self) {
            Self::Running(job) => {
                job.cancel.store(true, Ordering::Relaxed);
                Self::Stopping(job)
            }
            other => other,
        };
    }

    fn job(&self) -> Option<&ScanJob> {
        match self {
            Self::Running(job) | Self::Stopping(job) => Some(job),
            _ => None,
        }
    }

    pub fn progress(&self) -> Option<ScanProgress> {
        let job = self.job()?;
        Some(*job.progress.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn is_streaming(&self) -> bool {
        matches!(
            self.job().map(|job| &job.source),
            Some(Source::Initial { .. })
        )
    }

    pub fn trace_start(&self) -> Option<Instant> {
        match self {
            Self::Drawing { trace_start, .. } => *trace_start,
            _ => self.job()?.trace_start,
        }
    }

    /// Consume and submit a batch in one transition. The scanner is never
    /// polled again once its terminal event has been accepted by the worker.
    pub fn advance(
        &mut self,
        worker_busy: bool,
        submit: impl FnOnce(ScanUpdate) -> Result<WorkId, ()>,
    ) -> Result<(), ScanInterruption> {
        let job = match self {
            // Cancellation wins even when the last result was already queued.
            Self::Stopping(job) if job.drain_cancelled() => {
                *self = Self::Idle;
                return Err(ScanInterruption::Cancelled);
            }
            // The channel buffers batches during rasterization. Coalesce them
            // on the next available frame, without a second pending queue.
            Self::Running(job) if !worker_busy => job,
            _ => return Ok(()),
        };
        let update = match job.next_update() {
            Ok(Some(update)) => update,
            Ok(None) => return Ok(()),
            Err(error) => {
                *self = Self::Idle;
                return Err(ScanInterruption::Failed(error));
            }
        };
        let terminal = match update {
            ScanUpdate::Full(_) => true,
            ScanUpdate::Stream { kind, .. } => kind == BatchKind::Final,
        };
        let Ok(work) = submit(update) else {
            *self = Self::Idle;
            return Err(ScanInterruption::WorkerDisconnected);
        };
        if terminal {
            *self = Self::Drawing {
                work,
                trace_start: job.trace_start,
            };
        }
        Ok(())
    }

    pub fn finish(&mut self, completed: WorkId) -> bool {
        if matches!(self, Self::Drawing { work, .. } if *work == completed) {
            *self = Self::Idle;
            return true;
        }
        false
    }
}

impl ScanJob {
    fn next_update(&mut self) -> Result<Option<ScanUpdate>, String> {
        match &mut self.source {
            Source::Rescan(rx) => match rx.try_recv() {
                Ok(result) => result.map(|data| Some(ScanUpdate::Full(data))),
                Err(TryRecvError::Empty) => Ok(None),
                Err(TryRecvError::Disconnected) => Err(DISCONNECTED.into()),
            },
            Source::Initial { events, phase } => phase.drain(events),
        }
    }

    fn drain_cancelled(&self) -> bool {
        match &self.source {
            Source::Rescan(rx) => match rx.try_recv() {
                Ok(data) => {
                    defer_drop(data);
                    true
                }
                Err(err) => err == TryRecvError::Disconnected,
            },
            Source::Initial { events, .. } => loop {
                match events.try_recv() {
                    Ok(ScanStreamEvent::Started { .. }) => {}
                    Ok(ScanStreamEvent::Batch(batch)) => defer_drop(batch),
                    Ok(ScanStreamEvent::Finished(batch)) => {
                        defer_drop(batch);
                        return true;
                    }
                    Ok(ScanStreamEvent::Failed(_)) | Err(TryRecvError::Disconnected) => {
                        return true;
                    }
                    Err(TryRecvError::Empty) => return false,
                }
            },
        }
    }
}

impl Drop for ScanJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl StreamPhase {
    fn drain(&mut self, events: &Receiver<ScanStreamEvent>) -> Result<Option<ScanUpdate>, String> {
        use ScanStreamEvent::*;
        let mut batch = ScanBatch::default();
        let kind = loop {
            match events.try_recv() {
                Ok(Started {
                    root,
                    real_root,
                    root_identity,
                }) if matches!(self, Self::AwaitingStart) => {
                    *self = Self::FirstBatch(StreamRoot {
                        root,
                        real_root,
                        identity: root_identity,
                    });
                }
                Ok(Batch(data)) if !matches!(self, Self::AwaitingStart) => batch.merge_from(data),
                Ok(Finished(data)) if !matches!(self, Self::AwaitingStart) => {
                    batch.merge_from(data);
                    break BatchKind::Final;
                }
                Ok(Failed(error)) => return Err(error),
                Ok(_) | Err(TryRecvError::Disconnected) => return Err(DISCONNECTED.into()),
                Err(TryRecvError::Empty) if batch.is_empty() => return Ok(None),
                Err(TryRecvError::Empty) => break BatchKind::Preview,
            }
        };
        let start = match std::mem::replace(self, Self::SubsequentBatches) {
            Self::FirstBatch(root) => Some(root),
            Self::SubsequentBatches => None,
            Self::AwaitingStart => unreachable!("batches require a start event"),
        };
        Ok(Some(ScanUpdate::Stream { start, batch, kind }))
    }
}

#[cfg(test)]
impl ScanState {
    fn poll(&mut self, busy: bool) -> Result<Option<ScanUpdate>, ScanInterruption> {
        let mut update = None;
        self.advance(busy, |data| {
            update = Some(data);
            Ok(WorkId::default())
        })?;
        Ok(update)
    }

    fn with_source(source: Source) -> Self {
        Self::Running(ScanJob {
            cancel: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(Mutex::new(ScanProgress::default())),
            source,
            trace_start: None,
        })
    }

    pub fn test_stream(&mut self) -> mpsc::Sender<ScanStreamEvent> {
        let (tx, events) = mpsc::channel();
        *self = Self::with_source(Source::Initial {
            events,
            phase: StreamPhase::AwaitingStart,
        });
        tx
    }

    pub fn with_result(result: ScanResult) -> Self {
        let (tx, rx) = mpsc::channel();
        tx.send(Ok(result)).unwrap();
        Self::with_source(Source::Rescan(rx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn started() -> ScanStreamEvent {
        ScanStreamEvent::Started {
            root: "/disk".into(),
            real_root: "/volume".into(),
            root_identity: scan::FileIdentity {
                device: 1,
                inode: 2,
            },
        }
    }

    #[test]
    fn permission_results_are_consumed_once_and_disconnection_fails_closed() {
        for access in [Access::Granted, Access::Denied, Access::Unverified] {
            let (tx, rx) = mpsc::channel();
            let mut state = ScanState::Checking(rx);
            assert!(!state.poll_permission());
            assert_eq!(state.access(), Access::Unverified);
            tx.send(access).unwrap();
            assert_eq!(state.poll_permission(), access == Access::Granted);
            assert_eq!(state.access(), access);
            assert!(!state.poll_permission());
        }
        let (tx, rx) = mpsc::channel();
        let mut state = ScanState::Checking(rx);
        drop(tx);
        assert!(!state.poll_permission());
        assert!(matches!(state, ScanState::Unverified));
    }

    #[test]
    fn delayed_first_batch_keeps_the_root_and_coalesces_while_busy() {
        let mut state = ScanState::default();
        let tx = state.test_stream();
        tx.send(started()).unwrap();
        assert!(state.poll(false).unwrap().is_none());
        for index in 1..=3 {
            tx.send(ScanStreamEvent::Batch(ScanBatch {
                errors: vec![format!("error {index}")],
                skipped: index,
                ..Default::default()
            }))
            .unwrap();
            assert!(state.poll(true).unwrap().is_none());
        }
        let Some(ScanUpdate::Stream {
            start: Some(root),
            batch,
            kind: BatchKind::Preview,
        }) = state.poll(false).unwrap()
        else {
            panic!("expected a single first preview");
        };
        assert_eq!(root.root, PathBuf::from("/disk"));
        assert_eq!(root.real_root, PathBuf::from("/volume"));
        assert_eq!(root.identity.inode, 2);
        assert_eq!(batch.errors, ["error 1", "error 2", "error 3"]);
        assert_eq!(batch.skipped, 3);
        assert!(state.poll(false).unwrap().is_none());

        tx.send(ScanStreamEvent::Finished(ScanBatch::default()))
            .unwrap();
        drop(tx);
        assert!(state.poll(true).unwrap().is_none());
        assert!(matches!(
            state.poll(false).unwrap(),
            Some(ScanUpdate::Stream {
                start: None,
                kind: BatchKind::Final,
                ..
            })
        ));
        assert!(matches!(state, ScanState::Drawing { .. }));
        assert!(state.poll(false).unwrap().is_none());
        assert!(state.finish(WorkId::default()));
        assert!(!state.finish(WorkId::default()));
    }

    #[test]
    fn invalid_or_truncated_streams_never_publish_a_complete_map() {
        for events in [
            vec![],
            vec![started()],
            vec![started(), started()],
            vec![ScanStreamEvent::Batch(ScanBatch::default())],
            vec![ScanStreamEvent::Finished(ScanBatch::default())],
        ] {
            let mut state = ScanState::default();
            let tx = state.test_stream();
            for event in events {
                tx.send(event).unwrap();
            }
            drop(tx);
            assert!(matches!(
                state.poll(false),
                Err(ScanInterruption::Failed(_))
            ));
            assert!(matches!(state, ScanState::Idle));
            assert!(state.poll(false).unwrap().is_none());
        }
    }

    #[test]
    fn cancellation_waits_for_the_scanner_and_discards_queued_success() {
        let mut state = ScanState::default();
        let tx = state.test_stream();
        let signal = state.job().unwrap().cancel.clone();
        tx.send(started()).unwrap();
        state.stop();
        state.stop();
        assert!(signal.load(Ordering::Relaxed));
        assert!(matches!(state, ScanState::Stopping(_)));
        assert!(state.poll(false).unwrap().is_none());
        tx.send(ScanStreamEvent::Finished(ScanBatch::default()))
            .unwrap();
        assert!(matches!(state.poll(true), Err(ScanInterruption::Cancelled)));
        assert!(matches!(state, ScanState::Idle));
        assert!(state.poll(false).unwrap().is_none());

        let mut state = ScanState::with_result(crate::tests::snapshot());
        state.stop();
        assert!(matches!(
            state.poll(false),
            Err(ScanInterruption::Cancelled)
        ));
        assert!(matches!(state, ScanState::Idle));
    }

    #[test]
    fn failed_submission_never_enters_drawing() {
        let mut state = ScanState::with_result(crate::tests::snapshot());
        assert_eq!(
            state.advance(false, |_| Err(())),
            Err(ScanInterruption::WorkerDisconnected)
        );
        assert!(matches!(state, ScanState::Idle));
    }

    #[test]
    fn scanner_failure_before_start_and_disconnected_rescan_allow_retry() {
        let mut state = ScanState::default();
        let tx = state.test_stream();
        tx.send(ScanStreamEvent::Failed("cannot open root".into()))
            .unwrap();
        assert!(
            matches!(state.poll(false), Err(ScanInterruption::Failed(s)) if s == "cannot open root")
        );
        assert!(matches!(state, ScanState::Idle));
        let (tx, rx) = mpsc::channel();
        state = ScanState::with_source(Source::Rescan(rx));
        drop(tx);
        assert!(matches!(
            state.poll(false),
            Err(ScanInterruption::Failed(_))
        ));
        assert!(matches!(state, ScanState::Idle));
    }
}
