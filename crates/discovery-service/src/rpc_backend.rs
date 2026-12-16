//! RPC-based implementation of the storage interface and chain state.

use std::sync::Arc;

use async_trait::async_trait;
use discovery_core::events_backend::RawEventAccess;
use discovery_core::storage_backend::{
    RawStorageAccess, StorageBackend, StorageError, StorageSnapshot,
};
use futures::{StreamExt, TryStreamExt};
use serde::{de::DeserializeOwned, Serialize};
use starknet_core::types::{
    requests::GetStorageAtRequest, AddressFilter, BlockId, BlockStatus, BlockTag,
    BlockWithTxHashes, EmittedEvent, EventFilter, Felt, GetStorageAtResult,
    MaybePreConfirmedBlockWithTxHashes, StarknetError, StorageKey, StorageResponseFlag,
    StorageResult,
};
use starknet_providers::{
    jsonrpc::{
        HttpTransport, HttpTransportError, JsonRpcClient, JsonRpcMethod, JsonRpcResponse,
        JsonRpcTransport,
    },
    Provider, ProviderError, ProviderRequestData, ProviderResponseData,
};
use thiserror::Error;
use tokio::sync::{RwLock, Semaphore, SemaphorePermit};
use url::Url;

use crate::chain_state::{ChainHead, ChainState, ChainStateError};
use crate::config::RpcConfig;

/// Errors specific to the RPC backend.
#[derive(Debug, Error)]
pub enum RpcBackendError {
    /// Failed to build the HTTP client.
    #[error("failed to build HTTP client: {0}")]
    HttpClientBuild(#[source] reqwest::Error),
    /// Invalid RPC URL.
    #[error("invalid RPC URL: {0}")]
    InvalidUrl(#[source] url::ParseError),
    /// RPC request failed.
    #[error("RPC request failed: {0}")]
    Request(String),
    /// Unexpected response type from batch request.
    #[error("unexpected response type from batch request")]
    UnexpectedResponseType,
    /// A zero request limit would leave the backend unable to issue any call.
    #[error("max_concurrent_requests must be greater than zero")]
    InvalidMaxConcurrentRequests,
}

impl From<RpcBackendError> for StorageError {
    fn from(err: RpcBackendError) -> Self {
        StorageError::Backend(Box::new(err))
    }
}

/// [`JsonRpcTransport`] wrapper that caps how many JSON-RPC calls may be in
/// flight against the node at any moment.
///
/// Must stay at the transport layer: a `reqwest` connector layer gates only
/// connection establishment, so requests served by a pooled connection bypass it.
///
/// A permit covers exactly one HTTP round trip, so multi-round-trip operations
/// (`starknet_getEvents` pagination, chunked batch reads) release between calls.
struct LimitedTransport {
    transport: HttpTransport,
    request_permits: Semaphore,
}

impl LimitedTransport {
    /// Wraps `transport`, allowing at most `max_concurrent_requests` outbound
    /// JSON-RPC calls at a time.
    fn new(transport: HttpTransport, max_concurrent_requests: usize) -> Self {
        Self {
            transport,
            request_permits: Semaphore::new(max_concurrent_requests),
        }
    }

    /// Takes a permit for one outbound round trip. `request_permits` is private
    /// and never closed, so acquiring cannot fail.
    async fn acquire_request_permit(&self) -> SemaphorePermit<'_> {
        self.request_permits
            .acquire()
            .await
            .expect("request permits are never closed")
    }
}

#[async_trait]
impl JsonRpcTransport for LimitedTransport {
    type Error = HttpTransportError;

    async fn send_request<P, R>(
        &self,
        method: JsonRpcMethod,
        params: P,
    ) -> Result<JsonRpcResponse<R>, Self::Error>
    where
        P: Serialize + Send + Sync,
        R: DeserializeOwned + Send,
    {
        let _permit = self.acquire_request_permit().await;
        // Haven fork: time each round trip (target `rpc_timing`, debug level).
        let started = std::time::Instant::now();
        let result = self.transport.send_request(method, params).await;
        tracing::debug!(
            target: "rpc_timing",
            batch = 1usize,
            elapsed_ms = started.elapsed().as_millis() as u64,
            ok = result.is_ok(),
            "rpc round trip"
        );
        result
    }

    async fn send_requests<R>(
        &self,
        requests: R,
    ) -> Result<Vec<JsonRpcResponse<serde_json::Value>>, Self::Error>
    where
        R: AsRef<[ProviderRequestData]> + Send + Sync,
    {
        let _permit = self.acquire_request_permit().await;
        let batch = requests.as_ref().len();
        let started = std::time::Instant::now();
        let result = self.transport.send_requests(requests).await;
        tracing::debug!(
            target: "rpc_timing",
            batch,
            elapsed_ms = started.elapsed().as_millis() as u64,
            ok = result.is_ok(),
            "rpc round trip"
        );
        result
    }
}

/// Inner state shared across clones of RpcBackend.
struct RpcBackendInner {
    provider: JsonRpcClient<LimitedTransport>,
    head: RwLock<Option<ChainHead>>,
    max_batch_size: usize,
    event_page_size: usize,
    event_segment_blocks: usize,
    event_scan_parallelism: usize,
    /// Haven fork: without WS, the head fetched over RPC, reused for
    /// `HEAD_TTL` so a burst of requests (the SDK's pagination POSTs, several
    /// users) pays one `getBlockWithTxHashes(latest)`, not one each.
    polled_head: moka::sync::Cache<(), ChainHead>,
    /// Haven fork: block hash -> number, so a snapshot pinned to the hash of a
    /// head already fetched (or the `block_ref` of a later page) does not fetch
    /// the same block again. A hash names one block forever: entries never go stale.
    block_numbers: moka::sync::Cache<Felt, u64>,
}

/// Haven fork: how long a head polled over RPC is reused. Starknet makes a
/// block every few seconds; the WS indexer, when configured, keeps `head`
/// fresher and takes precedence.
const HEAD_TTL: std::time::Duration = std::time::Duration::from_secs(2);

/// RPC-based storage backend that reads from a StarkNet node via JSON-RPC.
///
/// This backend is cheaply cloneable and uses a connection pool with
/// configurable concurrency limits. Cloned instances share the same
/// underlying connection pool and request limiter.
#[derive(Clone)]
pub struct RpcBackend {
    inner: Arc<RpcBackendInner>,
}

impl RpcBackend {
    /// Creates a new RPC backend with the given configuration.
    ///
    /// Fails when `config.max_concurrent_requests` is zero, which would admit no
    /// outbound calls at all.
    pub fn new(config: RpcConfig) -> Result<Self, RpcBackendError> {
        if config.max_concurrent_requests == 0 {
            return Err(RpcBackendError::InvalidMaxConcurrentRequests);
        }

        let rpc_url = Url::parse(&config.url).map_err(RpcBackendError::InvalidUrl)?;

        let client = reqwest::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .pool_max_idle_per_host(config.max_idle_per_host)
            .build()
            .map_err(RpcBackendError::HttpClientBuild)?;

        let transport = LimitedTransport::new(
            HttpTransport::new_with_client(rpc_url, client),
            config.max_concurrent_requests,
        );
        let provider = JsonRpcClient::new(transport);

        Ok(Self {
            inner: Arc::new(RpcBackendInner {
                provider,
                head: RwLock::new(None),
                max_batch_size: config.max_batch_size,
                event_page_size: config.event_page_size,
                event_segment_blocks: config.event_segment_blocks,
                event_scan_parallelism: config.event_scan_parallelism.max(1),
                polled_head: moka::sync::Cache::builder()
                    .max_capacity(1)
                    .time_to_live(HEAD_TTL)
                    .build(),
                block_numbers: moka::sync::Cache::new(10_000),
            }),
        })
    }
}

#[async_trait]
impl StorageBackend for RpcBackend {
    type Snapshot = RpcSnapshot;

    async fn snapshot(
        &self,
        contract_address: Felt,
        block_id: Option<BlockId>,
    ) -> Result<Self::Snapshot, StorageError> {
        let block_id = block_id.unwrap_or(BlockId::Tag(BlockTag::Latest));
        let block_number = self.resolve_block_number(block_id).await?;
        Ok(RpcSnapshot {
            backend: self.clone(),
            contract_address,
            block_id,
            block_number,
        })
    }
}

impl RpcBackend {
    /// Resolves a `BlockId` to a concrete block number for snapshot pinning.
    ///
    /// `Number(n)` returns `n` directly; every other variant (`Tag(_)` or
    /// `Hash(_)`) is resolved authoritatively via `get_block_with_tx_hashes`,
    /// which returns either a `Block` or `PreConfirmedBlock` variant — both
    /// carry `block_number`. RPC errors propagate.
    async fn resolve_block_number(&self, block_id: BlockId) -> Result<u64, StorageError> {
        if let BlockId::Number(n) = block_id {
            return Ok(n);
        }
        // Haven fork: a hash already seen resolves without a round trip.
        if let BlockId::Hash(hash) = block_id {
            if let Some(n) = self.inner.block_numbers.get(&hash) {
                return Ok(n);
            }
        }
        let block = self
            .inner
            .provider
            .get_block_with_tx_hashes(block_id)
            .await
            .map_err(|e| RpcBackendError::Request(e.to_string()))?;
        Ok(match block {
            MaybePreConfirmedBlockWithTxHashes::Block(b) => {
                self.inner
                    .block_numbers
                    .insert(b.block_hash, b.block_number);
                b.block_number
            }
            MaybePreConfirmedBlockWithTxHashes::PreConfirmedBlock(b) => b.block_number,
        })
    }
}

/// Snapshot of storage at a specific block, accessed via RPC.
#[derive(Clone)]
pub struct RpcSnapshot {
    backend: RpcBackend,
    contract_address: Felt,
    block_id: BlockId,
    block_number: u64,
}

impl RpcSnapshot {
    /// Builds and sends a batch `get_storage_at` request for the given slots,
    /// optionally including response flags (e.g. `IncludeLastUpdateBlock`).
    async fn send_batch_storage_request(
        &self,
        slots: &[Felt],
        response_flags: Option<Vec<StorageResponseFlag>>,
    ) -> Result<Vec<ProviderResponseData>, StorageError> {
        let contract_address = self.contract_address;

        let requests: Vec<ProviderRequestData> = slots
            .iter()
            .map(|&slot| {
                ProviderRequestData::GetStorageAt(GetStorageAtRequest {
                    contract_address,
                    key: StorageKey(format!("{slot:#x}")),
                    block_id: self.block_id,
                    response_flags: response_flags.clone(),
                })
            })
            .collect();

        self.backend
            .inner
            .provider
            .batch_requests(&requests)
            .await
            .map_err(|e| match &e {
                ProviderError::StarknetError(StarknetError::ContractNotFound) => {
                    StorageError::ContractNotFound
                }
                _ => StorageError::from(RpcBackendError::Request(e.to_string())),
            })
    }

    /// Executes a batch `get_storage_at` request (values only).
    async fn batch_read(&self, slots: &[Felt]) -> Result<Vec<Felt>, StorageError> {
        self.send_batch_storage_request(slots, None)
            .await?
            .into_iter()
            .map(|resp| match resp {
                ProviderResponseData::GetStorageAt(result) => Ok(result.value()),
                _ => Err(RpcBackendError::UnexpectedResponseType.into()),
            })
            .collect()
    }

    /// Executes a batch `get_storage_at` request with `IncludeLastUpdateBlock` flag.
    async fn batch_read_with_block(
        &self,
        slots: &[Felt],
    ) -> Result<Vec<StorageResult>, StorageError> {
        let flags = vec![StorageResponseFlag::IncludeLastUpdateBlock];
        self.send_batch_storage_request(slots, Some(flags))
            .await?
            .into_iter()
            .map(|resp| match resp {
                ProviderResponseData::GetStorageAt(GetStorageAtResult::ValueWithMetadata(
                    result,
                )) => Ok(result),
                _ => Err(RpcBackendError::UnexpectedResponseType.into()),
            })
            .collect()
    }
}

#[async_trait]
impl RawStorageAccess for RpcSnapshot {
    async fn read_slot(&self, slot: Felt) -> Result<Felt, StorageError> {
        self.backend
            .inner
            .provider
            .get_storage_at(self.contract_address, slot, self.block_id, None)
            .await
            .map(|result| result.value())
            .map_err(|e| match &e {
                ProviderError::StarknetError(StarknetError::ContractNotFound) => {
                    StorageError::ContractNotFound
                }
                _ => RpcBackendError::Request(e.to_string()).into(),
            })
    }

    async fn read_slots(&self, slots: Vec<Felt>) -> Result<Vec<Felt>, StorageError> {
        if slots.is_empty() {
            return Ok(vec![]);
        }
        if slots.len() == 1 {
            return Ok(vec![self.read_slot(slots[0]).await?]);
        }

        // Haven fork: chunks go out concurrently instead of one after the other.
        // The transport semaphore (`max_concurrent_requests`) still caps how
        // many are in flight across the whole process.
        let chunks = futures::future::try_join_all(
            slots
                .chunks(self.backend.inner.max_batch_size)
                .map(|chunk| self.batch_read(chunk)),
        )
        .await?;
        Ok(chunks.into_iter().flatten().collect())
    }

    async fn read_slots_with_block(
        &self,
        slots: Vec<Felt>,
    ) -> Result<Vec<StorageResult>, StorageError> {
        if slots.is_empty() {
            return Ok(vec![]);
        }

        // Haven fork: concurrent chunks, as in `read_slots`.
        let chunks = futures::future::try_join_all(
            slots
                .chunks(self.backend.inner.max_batch_size)
                .map(|chunk| self.batch_read_with_block(chunk)),
        )
        .await?;
        Ok(chunks.into_iter().flatten().collect())
    }
}

#[async_trait]
impl RawEventAccess for RpcSnapshot {
    async fn get_events(
        &self,
        keys: &[Vec<Felt>],
        from_block: BlockId,
        to_block: BlockId,
    ) -> Result<Vec<EmittedEvent>, StorageError> {
        // TODO: history queries spanning a large block range bottleneck here
        // on an unbounded `starknet_getEvents` scan against the node. Pre-index
        // privacy-pool events (at minimum withdrawals, which drive the history
        // feed) locally so history can be served from our own store instead of
        // re-querying the RPC on every request.

        // Strip trailing empty key vecs — they mean "wildcard" in our trait but
        // some RPC implementations (e.g. devnet) treat them as "match nothing".
        let trimmed_keys: Vec<Vec<Felt>> = {
            let end = keys
                .iter()
                .rposition(|v| !v.is_empty())
                .map_or(0, |i| i + 1);
            keys[..end].to_vec()
        };

        let keys = if trimmed_keys.is_empty() {
            None
        } else {
            Some(trimmed_keys)
        };

        // Haven fork: a wide window is read as segments, several at a time.
        // Segments tile the window in block order without overlap, and their
        // results are concatenated in that order, so the caller gets the same
        // events, in the same order, as from one serial scan.
        let segments = self.event_segments(from_block, to_block);
        let mut all_events = if segments.len() <= 1 {
            self.scan_events(&keys, from_block, to_block).await?
        } else {
            let pages: Vec<Vec<EmittedEvent>> = futures::stream::iter(
                segments
                    .into_iter()
                    .map(|(from, to)| self.scan_events(&keys, from, to)),
            )
            .buffered(self.backend.inner.event_scan_parallelism)
            .try_collect()
            .await?;
            pages.into_iter().flatten().collect()
        };

        patch_pre_confirmed_block_number(self.block_number, &mut all_events);

        Ok(all_events)
    }

    fn block_id(&self) -> BlockId {
        self.block_id
    }

    fn block_number(&self) -> u64 {
        self.block_number
    }
}

impl RpcSnapshot {
    /// Haven fork: the segments `get_events` reads `[from_block, to_block]` as.
    ///
    /// Only a numeric window is split. A window topped by the snapshot's own
    /// tag (a fresh history page pinned to `PreConfirmed`) is split over the
    /// snapshot's block number, and the topmost segment keeps the tag so
    /// head-of-chain events stay included. Anything else is one segment.
    fn event_segments(&self, from_block: BlockId, to_block: BlockId) -> Vec<(BlockId, BlockId)> {
        let segment_blocks = self.backend.inner.event_segment_blocks as u64;
        let BlockId::Number(from) = from_block else {
            return vec![(from_block, to_block)];
        };
        let to = match to_block {
            BlockId::Number(to) => to,
            _ if to_block == self.block_id => self.block_number,
            _ => return vec![(from_block, to_block)],
        };
        if segment_blocks == 0 || to < from || to - from < segment_blocks {
            return vec![(from_block, to_block)];
        }
        let mut segments = Vec::new();
        let mut start = from;
        loop {
            let end = start.saturating_add(segment_blocks - 1);
            if end >= to {
                segments.push((BlockId::Number(start), to_block));
                return segments;
            }
            segments.push((BlockId::Number(start), BlockId::Number(end)));
            start = end + 1;
        }
    }

    /// One serial `starknet_getEvents` scan of a window, following the node's
    /// continuation tokens until the window is exhausted.
    async fn scan_events(
        &self,
        keys: &Option<Vec<Vec<Felt>>>,
        from_block: BlockId,
        to_block: BlockId,
    ) -> Result<Vec<EmittedEvent>, StorageError> {
        let filter = EventFilter {
            from_block: Some(from_block),
            to_block: Some(to_block),
            address: Some(AddressFilter::Single(self.contract_address)),
            keys: keys.clone(),
        };

        let mut all_events = Vec::new();
        let mut continuation_token = None;

        loop {
            let page = self
                .backend
                .inner
                .provider
                .get_events(
                    filter.clone(),
                    continuation_token,
                    self.backend.inner.event_page_size as u64,
                )
                .await
                .map_err(|e| RpcBackendError::Request(e.to_string()))?;

            all_events.reserve(page.events.len());
            all_events.extend(page.events);

            match page.continuation_token {
                Some(token) => continuation_token = Some(token),
                None => break,
            }
        }

        Ok(all_events)
    }
}

/// TODO: Pathfinder workaround — pre-confirmed events are returned with
/// `block_number: None`. Fill the gap using the snapshot's resolved block
/// number (which is `cached_head + 1` when the snapshot is pinned to
/// `Tag(PreConfirmed)`). Remove once
/// <https://github.com/equilibriumco/pathfinder/pull/3348> is included in a
/// Pathfinder release and rolled out across RPC providers.
fn patch_pre_confirmed_block_number(snapshot_block_number: u64, events: &mut [EmittedEvent]) {
    for event in events.iter_mut() {
        if event.block_number.is_none() {
            event.block_number = Some(snapshot_block_number);
        }
    }
}

#[async_trait]
impl ChainState for RpcBackend {
    async fn get_head(&self) -> Option<ChainHead> {
        if let Some(head) = *self.inner.head.read().await {
            return Some(head);
        }
        // Haven fork: reuse a head polled less than HEAD_TTL ago.
        if let Some(head) = self.inner.polled_head.get(&()) {
            return Some(head);
        }

        // Fallback: fetch latest block via RPC when WS subscription hasn't
        // provided a head yet (e.g. WS not available on the node).
        let block = self
            .inner
            .provider
            .get_block_with_tx_hashes(BlockId::Tag(BlockTag::Latest))
            .await
            .ok()?;

        match block {
            MaybePreConfirmedBlockWithTxHashes::Block(head) => {
                let head = ChainHead {
                    block_number: head.block_number,
                    block_hash: head.block_hash,
                    timestamp: head.timestamp,
                };
                // The snapshot is pinned to this hash next; knowing its number
                // spares `resolve_block_number` the same fetch.
                self.inner
                    .block_numbers
                    .insert(head.block_hash, head.block_number);
                self.inner.polled_head.insert((), head);
                Some(head)
            }
            MaybePreConfirmedBlockWithTxHashes::PreConfirmedBlock(_) => None,
        }
    }

    async fn set_head(&self, head: ChainHead) {
        *self.inner.head.write().await = Some(head);
    }

    async fn is_canonical(&self, block_hash: Felt) -> Result<bool, ChainStateError> {
        // Two round trips: a height addresses exactly one block, so hash ->
        // height -> hash decides canonicity where knowing the hash cannot.
        // Haven fork: the hash of the current head (from WS or polled less than
        // HEAD_TTL ago) is canonical by definition; no round trip.
        if self
            .known_head()
            .await
            .is_some_and(|head| head.block_hash == block_hash)
        {
            return Ok(true);
        }
        let block = match self.block_by_id(BlockId::Hash(block_hash)).await? {
            Some(block) => block,
            None => return Ok(false),
        };
        self.inner
            .block_numbers
            .insert(block.block_hash, block.block_number);
        // Except once the block is final: an L1-accepted block had its state
        // update finalized on Ethereum, so no reorg can replace it and the
        // second round trip cannot change the answer.
        if block.status == BlockStatus::AcceptedOnL1 {
            return Ok(true);
        }
        Ok(self
            .block_by_id(BlockId::Number(block.block_number))
            .await?
            .is_some_and(|candidate| candidate.block_hash == block_hash))
    }
}

impl RpcBackend {
    /// Haven fork: the head known without a round trip (WS or the polled cache).
    async fn known_head(&self) -> Option<ChainHead> {
        if let Some(head) = *self.inner.head.read().await {
            return Some(head);
        }
        self.inner.polled_head.get(&())
    }

    /// Fetches the accepted block `block_id` addresses, or `None` when the node
    /// has no such block. A pre-confirmed block is `None`: it carries no hash.
    async fn block_by_id(
        &self,
        block_id: BlockId,
    ) -> Result<Option<BlockWithTxHashes>, ChainStateError> {
        match self.inner.provider.get_block_with_tx_hashes(block_id).await {
            Ok(MaybePreConfirmedBlockWithTxHashes::Block(block)) => Ok(Some(block)),
            Ok(MaybePreConfirmedBlockWithTxHashes::PreConfirmedBlock(_)) => Ok(None),
            Err(ProviderError::StarknetError(StarknetError::BlockNotFound)) => Ok(None),
            Err(error) => Err(ChainStateError::RpcError(error)),
        }
    }
}

#[async_trait]
impl StorageSnapshot for RpcSnapshot {
    fn contract_address(&self) -> Felt {
        self.contract_address
    }

    fn block_id(&self) -> BlockId {
        self.block_id
    }
}
