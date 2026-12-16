//! Tests that `RpcSnapshot::get_events` reads a wide block window as several
//! segments at once (the node pages a window by block range, one round trip per
//! page) and returns exactly what one serial scan would.
//!
//! ## Running tests
//!
//! ```sh
//! cargo test -p discovery-service --test test_rpc_event_segments
//! ```

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use discovery_core::events_backend::RawEventAccess;
use discovery_core::storage_backend::StorageBackend;
use discovery_service::config::RpcConfig;
use discovery_service::rpc_backend::RpcBackend;
use serde_json::{json, Value};
use starknet_core::types::{BlockId, Felt};
use tokio::net::TcpListener;

const RESPONSE_DELAY: Duration = Duration::from_millis(100);
const CONTRACT_ADDRESS: Felt = Felt::from_hex_unchecked("0x1234");
const SEGMENT_BLOCKS: usize = 100;

/// One event on every block that is a multiple of 50.
const EVENT_EVERY: u64 = 50;

#[derive(Default)]
struct Node {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    /// `(from, to, continued)` of every `starknet_getEvents` call, in arrival
    /// order; `continued` = the call carried a continuation token.
    calls: Mutex<Vec<(u64, u64, bool)>>,
}

fn block_number(value: &Value) -> u64 {
    value
        .get("block_number")
        .and_then(Value::as_u64)
        .expect("mock node only serves block numbers")
}

/// Answers `starknet_getEvents` the way a node that pages by block range does:
/// each response covers at most `SEGMENT_BLOCKS` blocks and carries a
/// continuation token (the next block to read) until the window is done.
async fn handle(State(node): State<Arc<Node>>, Json(body): Json<Value>) -> Json<Value> {
    let in_flight = node.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    node.peak_in_flight.fetch_max(in_flight, Ordering::SeqCst);

    let filter = &body["params"]["filter"];
    let from = block_number(&filter["from_block"]);
    let to = block_number(&filter["to_block"]);
    let token = filter.get("continuation_token").and_then(Value::as_str);
    let start = token.map_or(from, |token| token.parse().expect("numeric token"));
    node.calls.lock().unwrap().push((from, to, token.is_some()));

    tokio::time::sleep(RESPONSE_DELAY).await;

    let page_end = to.min(start + SEGMENT_BLOCKS as u64 - 1);
    let events: Vec<Value> = (start..=page_end)
        .filter(|block| block % EVENT_EVERY == 0)
        .map(|block| {
            json!({
                "from_address": "0x1234",
                "keys": ["0x1"],
                "data": [],
                "block_hash": format!("{block:#x}"),
                "block_number": block,
                "transaction_hash": format!("{:#x}", block + 1),
                "transaction_index": 0,
                "event_index": 0,
            })
        })
        .collect();
    let mut chunk = json!({ "events": events });
    if page_end < to {
        chunk["continuation_token"] = json!((page_end + 1).to_string());
    }

    node.in_flight.fetch_sub(1, Ordering::SeqCst);
    Json(json!({ "jsonrpc": "2.0", "id": body["id"], "result": chunk }))
}

async fn spawn_node() -> (String, Arc<Node>) {
    let node = Arc::new(Node::default());
    let router = Router::new()
        .route("/", post(handle))
        .with_state(Arc::clone(&node));
    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("bind mock node");
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve");
    });
    (url, node)
}

async fn snapshot_with(
    url: String,
    event_segment_blocks: usize,
    event_scan_parallelism: usize,
) -> discovery_service::rpc_backend::RpcSnapshot {
    let backend = RpcBackend::new(RpcConfig {
        url,
        max_concurrent_requests: 10,
        max_idle_per_host: 32,
        event_page_size: 1024,
        event_segment_blocks,
        event_scan_parallelism,
        ..Default::default()
    })
    .expect("backend");
    backend
        .snapshot(CONTRACT_ADDRESS, Some(BlockId::Number(1)))
        .await
        .expect("snapshot")
}

fn blocks_of(events: &[starknet_core::types::EmittedEvent]) -> Vec<u64> {
    events.iter().map(|e| e.block_number.unwrap()).collect()
}

async fn scan(
    snapshot: &discovery_service::rpc_backend::RpcSnapshot,
    from: u64,
    to: u64,
) -> Vec<u64> {
    let events = snapshot
        .get_events(
            &[vec![Felt::ONE]],
            BlockId::Number(from),
            BlockId::Number(to),
        )
        .await
        .expect("get_events");
    blocks_of(&events)
}

#[tokio::test]
async fn wide_window_is_read_as_parallel_segments_in_block_order() {
    let (url, node) = spawn_node().await;
    let snapshot = snapshot_with(url, 1000, 4).await;

    // 10_000 blocks = ten 1000-block segments, each of ten node pages.
    let blocks = scan(&snapshot, 0, 9_999).await;

    let expected: Vec<u64> = (0..10_000).filter(|b| b % EVENT_EVERY == 0).collect();
    assert_eq!(blocks, expected, "same events, same order, none twice");

    let peak = node.peak_in_flight.load(Ordering::SeqCst);
    assert_eq!(peak, 4, "segments run at the configured parallelism");
}

#[tokio::test]
async fn segments_tile_the_window_without_gaps_or_overlap() {
    let (url, node) = spawn_node().await;
    let snapshot = snapshot_with(url, 1000, 4).await;

    scan(&snapshot, 250, 3_499).await;

    let mut firsts: Vec<(u64, u64)> = node
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, _, continued)| !continued)
        .map(|&(from, to, _)| (from, to))
        .collect();
    firsts.sort();
    assert_eq!(
        firsts,
        vec![(250, 1249), (1250, 2249), (2250, 3249), (3250, 3499)]
    );
}

#[tokio::test]
async fn narrow_window_is_a_single_serial_scan() {
    let (url, node) = spawn_node().await;
    let snapshot = snapshot_with(url, 1000, 4).await;

    let blocks = scan(&snapshot, 0, 999).await;

    assert_eq!(blocks.len(), 20);
    assert_eq!(node.peak_in_flight.load(Ordering::SeqCst), 1);
    assert_eq!(
        node.calls.lock().unwrap().len(),
        10,
        "ten pages, one window"
    );
}

#[tokio::test]
async fn parallelism_of_one_matches_the_serial_scan() {
    let (url, node) = spawn_node().await;
    let snapshot = snapshot_with(url, 1000, 1).await;

    let blocks = scan(&snapshot, 0, 4_999).await;

    let expected: Vec<u64> = (0..5_000).filter(|b| b % EVENT_EVERY == 0).collect();
    assert_eq!(blocks, expected);
    assert_eq!(node.peak_in_flight.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn segment_size_zero_disables_splitting() {
    let (url, node) = spawn_node().await;
    let snapshot = snapshot_with(url, 0, 4).await;

    let blocks = scan(&snapshot, 0, 4_999).await;

    assert_eq!(blocks.len(), 100);
    assert_eq!(node.peak_in_flight.load(Ordering::SeqCst), 1);
}
