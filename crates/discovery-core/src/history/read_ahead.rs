//! Haven fork: reads ahead for the backward history scan.
//!
//! The scan walks note blocks one at a time, and each step waits on its own
//! round trips: a refill of one note slot, the withdrawals in the gap above
//! the note, and the note block's events. [`ReadAhead`] wraps the snapshot the
//! scan reads from. Ahead of the scan it reads the next notes of every
//! subchannel in one batch, which names the next note blocks, then fetches
//! those blocks' events and the withdrawals over the whole stretch above them,
//! all at once. The scan then runs exactly as before, call for call and charge
//! for charge, and each call it makes is answered from what was read ahead
//! when that covers it, or from the snapshot otherwise.
//!
//! The scan's results therefore do not depend on the read-ahead: the same
//! transactions, the same cursor, the same page ends and the same budget
//! errors. What was read beyond the page's end is dropped. The read-ahead is
//! not charged to the page's [`IoBudget`] (charging it would move the page
//! ends); it is bounded by it instead: it never reads below what the remaining
//! budget could still scan.

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use async_trait::async_trait;
use futures::{stream, StreamExt};
use starknet_core::types::{BlockId, StorageResult};
use starknet_types_core::felt::Felt;
use tracing::debug;

use super::types::HistoryCursor;
use crate::discovery::{COST_BLOCK_EVENTS_QUERY, COST_EVENTS_CHUNK, EVENTS_COST_CHUNK_SIZE};
use crate::io_budget::IoBudget;
use crate::privacy_pool::events::{IEvents, PrivacyPoolEvent};
use crate::privacy_pool::hashes::compute_note_id;
use crate::privacy_pool::types::{
    EncChannelInfo, EncOutgoingChannelInfo, EncPrivateKey, EncSubchannelInfo,
};
use crate::privacy_pool::views::IViews;
use crate::storage_backend::StorageError;

/// Note indices read ahead per subchannel in one round.
const READ_AHEAD_NOTES: u64 = 32;
/// Note blocks whose events one round fetches, at most.
const MAX_BLOCKS_AHEAD: usize = 64;
/// Block-event queries in flight at once. Every round trip still takes a
/// permit of the transport's own limit (`max_concurrent_requests`).
const BLOCK_EVENTS_PARALLELISM: usize = 8;

/// The user's withdrawals over `[lo, hi]`, oldest first, as
/// `get_withdrawal_events` returns them.
struct Withdrawals {
    lo: u64,
    hi_id: BlockId,
    hi_number: u64,
    events: Vec<PrivacyPoolEvent>,
}

#[derive(Default)]
struct Cache {
    notes: HashMap<Felt, StorageResult>,
    blocks: HashMap<u64, Vec<PrivacyPoolEvent>>,
    withdrawals: Option<Withdrawals>,
}

/// A snapshot with the history scan's next reads fetched ahead of it.
pub(crate) struct ReadAhead<'a, B> {
    inner: &'a B,
    user_address: Felt,
    /// Off, every read goes straight to the snapshot: the scan as it was.
    enabled: bool,
    cache: Mutex<Cache>,
}

impl<'a, B: IViews + IEvents> ReadAhead<'a, B> {
    pub(crate) fn new(inner: &'a B, user_address: Felt, enabled: bool) -> Self {
        Self {
            inner,
            user_address,
            enabled,
            cache: Mutex::new(Cache::default()),
        }
    }

    fn cache(&self) -> std::sync::MutexGuard<'_, Cache> {
        self.cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The scan's upper bound, as `process_next_block` resolves it.
    fn upper(&self, cursor: &HistoryCursor) -> (u64, BlockId) {
        match cursor.begin_block_number {
            Some(block_number) => (block_number, BlockId::Number(block_number)),
            None => (
                IEvents::block_number(self.inner),
                IEvents::block_id(self.inner),
            ),
        }
    }

    /// Whether the scan's next step would read something not fetched yet: a
    /// subchannel's next note or the one after it (the refill once it is
    /// drained), or the events of the next note block.
    pub(crate) fn wants_more(&self, cursor: &HistoryCursor) -> bool {
        if !self.enabled {
            return false;
        }
        let cache = self.cache();
        let (upper, _) = self.upper(cursor);
        let mut next_block: Option<u64> = None;
        for subchannel in &cursor.subchannels {
            let Some(next_index) = subchannel.next_index else {
                continue;
            };
            let lowest = next_index.saturating_sub(1);
            for index in (lowest..=next_index).rev() {
                let note_id = compute_note_id(&subchannel.channel_key, subchannel.token, index);
                match cache.notes.get(&note_id) {
                    None => return true,
                    Some(note) if index == next_index && note.last_update_block <= upper => {
                        next_block = next_block.max(Some(note.last_update_block));
                    }
                    Some(_) => {}
                }
            }
        }
        next_block.is_some_and(|block| !cache.blocks.contains_key(&block))
    }

    /// Reads ahead from where the cursor stands: up to `READ_AHEAD_NOTES`
    /// notes per subchannel, then, at once, the events of the note blocks
    /// they name (at most as many as the transactions still missing) and the
    /// withdrawals over the gaps above them. Nothing is charged to `budget`; it bounds how far down the
    /// read goes. A failed read is dropped and the read-ahead stops for the
    /// rest of the page: the scan reads what is missing itself.
    pub(crate) async fn prefetch(
        &self,
        cursor: &HistoryCursor,
        max_transactions: usize,
        budget: &IoBudget,
    ) -> bool {
        self.prefetch_inner(cursor, max_transactions, budget).await
    }

    /// Reads the notes `note_ids` not read yet, in one batch. `false` when the
    /// read failed.
    async fn read_notes(&self, note_ids: &[Felt]) -> Result<usize, ()> {
        let missing: Vec<Felt> = {
            let cache = self.cache();
            note_ids
                .iter()
                .filter(|note_id| !cache.notes.contains_key(note_id))
                .copied()
                .collect()
        };
        if missing.is_empty() {
            return Ok(0);
        }
        match self.inner.get_notes_batch_with_block(&missing).await {
            Ok(results) if results.len() == missing.len() => {
                let mut cache = self.cache();
                for (note_id, result) in missing.iter().zip(results) {
                    cache.notes.insert(*note_id, result);
                }
                Ok(missing.len())
            }
            Ok(_) => Err(()),
            Err(error) => {
                debug!(%error, "history read-ahead: notes read failed");
                Err(())
            }
        }
    }

    /// The note ids of `count` indices per active subchannel, from its next
    /// index down.
    fn window(cursor: &HistoryCursor, count: u64) -> Vec<Felt> {
        let mut note_ids = Vec::new();
        for subchannel in &cursor.subchannels {
            let Some(next_index) = subchannel.next_index else {
                continue;
            };
            let lowest = next_index.saturating_sub(count.max(1) - 1);
            for index in (lowest..=next_index).rev() {
                note_ids.push(compute_note_id(
                    &subchannel.channel_key,
                    subchannel.token,
                    index,
                ));
            }
        }
        note_ids
    }

    async fn prefetch_inner(
        &self,
        cursor: &HistoryCursor,
        max_transactions: usize,
        budget: &IoBudget,
    ) -> bool {
        // How far down the remaining budget could still scan withdrawals.
        let (upper, upper_id) = self.upper(cursor);
        let affordable_chunks = (budget.remaining() / COST_EVENTS_CHUNK) as u64;
        if affordable_chunks == 0 {
            return true;
        }
        let affordable_span = affordable_chunks.saturating_mul(EVENTS_COST_CHUNK_SIZE as u64);
        let floor = upper.saturating_sub(affordable_span - 1);
        let reachable =
            |block: u64| block > 0 && block <= upper && block.saturating_add(1) >= floor;

        // 1. Each subchannel's next note, as the scan reads it anyway. Only
        //    when one of them sits within reach is the window read ahead: a
        //    page spent on the gap above the newest note reads nothing more.
        let heads = Self::window(cursor, 1);
        let Ok(mut notes_read) = self.read_notes(&heads).await else {
            return false;
        };
        let any_head_reachable = {
            let cache = self.cache();
            heads
                .iter()
                .filter_map(|note_id| cache.notes.get(note_id))
                .any(|note| reachable(note.last_update_block))
        };
        if !any_head_reachable {
            return true;
        }
        // One transaction can hold many notes of a subchannel, so the notes
        // window is not cut by the page size; the note blocks are, below.
        let note_ids = Self::window(cursor, READ_AHEAD_NOTES);
        match self.read_notes(&note_ids).await {
            Ok(read) => notes_read += read,
            Err(()) => return false,
        }

        // 2. The note blocks they name, newest first, within reach.
        let note_blocks: BTreeSet<u64> = {
            let cache = self.cache();
            note_ids
                .iter()
                .filter_map(|note_id| cache.notes.get(note_id))
                .map(|note| note.last_update_block)
                .filter(|&block| reachable(block))
                .collect()
        };
        // A note block usually gives the page one transaction or more: the
        // transactions still missing bound the blocks worth reading.
        let max_blocks = MAX_BLOCKS_AHEAD
            .min(max_transactions.max(1))
            .min(budget.remaining() / COST_BLOCK_EVENTS_QUERY);
        let reachable: Vec<u64> = note_blocks.iter().rev().copied().take(max_blocks).collect();
        let Some(&lowest_block) = reachable.last() else {
            return true;
        };
        let blocks_to_fetch: Vec<u64> = {
            let cache = self.cache();
            reachable
                .iter()
                .copied()
                .filter(|block| !cache.blocks.contains_key(block))
                .collect()
        };

        // 3. The withdrawals above the lowest of them, extending what was read
        //    before downwards.
        let wanted_lo = lowest_block.saturating_add(1).max(floor);
        let withdrawals_range: Option<(u64, BlockId)> = {
            let cache = self.cache();
            match &cache.withdrawals {
                // What was read reaches down to (or below) the bound: extend it.
                Some(read) if read.hi_number >= upper && upper.saturating_add(1) >= read.lo => {
                    (wanted_lo < read.lo).then(|| (wanted_lo, BlockId::Number(read.lo - 1)))
                }
                _ => (wanted_lo <= upper).then_some((wanted_lo, upper_id)),
            }
        };

        let inner = self.inner;
        let blocks_read =
            stream::iter(blocks_to_fetch)
                .map(|block| async move {
                    (block, inner.get_block_events(BlockId::Number(block)).await)
                })
                .buffered(BLOCK_EVENTS_PARALLELISM)
                .collect::<Vec<_>>();
        let withdrawals_read = async {
            match withdrawals_range {
                Some((lo, hi_id)) => Some((
                    lo,
                    hi_id,
                    inner
                        .get_withdrawal_events(self.user_address, BlockId::Number(lo), hi_id)
                        .await,
                )),
                None => None,
            }
        };
        let (blocks_read, withdrawals_read) = futures::join!(blocks_read, withdrawals_read);

        let mut cache = self.cache();
        let mut all_ok = true;
        let mut blocks_ok = 0usize;
        for (block, result) in blocks_read {
            match result {
                Ok(events) => {
                    cache.blocks.insert(block, events);
                    blocks_ok += 1;
                }
                Err(_) => all_ok = false,
            }
        }
        let mut withdrawal_blocks = 0u64;
        if let Some((_, _, Err(_))) = &withdrawals_read {
            all_ok = false;
        }
        if let Some((lo, hi_id, Ok(events))) = withdrawals_read {
            let hi_number = match hi_id {
                BlockId::Number(number) => number,
                _ => upper,
            };
            withdrawal_blocks = hi_number.saturating_sub(lo) + 1;
            match cache.withdrawals.take() {
                Some(mut read) if hi_number.saturating_add(1) == read.lo => {
                    let mut merged = events;
                    merged.append(&mut read.events);
                    read.events = merged;
                    read.lo = lo;
                    cache.withdrawals = Some(read);
                }
                _ => {
                    cache.withdrawals = Some(Withdrawals {
                        lo,
                        hi_id,
                        hi_number,
                        events,
                    });
                }
            }
        }
        debug!(
            notes_read,
            blocks_read = blocks_ok,
            withdrawal_blocks,
            "history read-ahead"
        );
        all_ok
    }

    /// The withdrawals over `[from, to]` from what was read ahead, when that
    /// covers the window exactly as a query of it would.
    fn cached_withdrawals(
        &self,
        address: Felt,
        from_block: BlockId,
        to_block: BlockId,
    ) -> Option<Vec<PrivacyPoolEvent>> {
        if address != self.user_address {
            return None;
        }
        let BlockId::Number(from) = from_block else {
            return None;
        };
        let cache = self.cache();
        let read = cache.withdrawals.as_ref()?;
        if from < read.lo {
            return None;
        }
        let to = if to_block == read.hi_id {
            read.hi_number
        } else {
            match (to_block, read.hi_id) {
                (BlockId::Number(to), BlockId::Number(_)) if to <= read.hi_number => to,
                // Over a hash, every block up to its number is final. Over a
                // tag, the top block may still be pre-confirmed and answer
                // differently by number, so only the blocks below it count.
                (BlockId::Number(to), BlockId::Hash(_)) if to <= read.hi_number => to,
                (BlockId::Number(to), BlockId::Tag(_)) if to < read.hi_number => to,
                _ => return None,
            }
        };
        Some(
            read.events
                .iter()
                .filter(|event| event.block_number >= from && event.block_number <= to)
                .cloned()
                .collect(),
        )
    }
}

#[async_trait]
impl<B: IViews + IEvents> IViews for ReadAhead<'_, B> {
    async fn channel_exists(&self, channel_marker: Felt) -> Result<bool, StorageError> {
        self.inner.channel_exists(channel_marker).await
    }

    async fn get_num_of_channels(&self, recipient_addr: Felt) -> Result<u64, StorageError> {
        self.inner.get_num_of_channels(recipient_addr).await
    }

    async fn subchannel_exists(&self, subchannel_marker: Felt) -> Result<bool, StorageError> {
        self.inner.subchannel_exists(subchannel_marker).await
    }

    async fn get_subchannel_info(
        &self,
        subchannel_id: Felt,
    ) -> Result<EncSubchannelInfo, StorageError> {
        self.inner.get_subchannel_info(subchannel_id).await
    }

    async fn get_outgoing_channel_info(
        &self,
        outgoing_channel_id: Felt,
    ) -> Result<EncOutgoingChannelInfo, StorageError> {
        self.inner
            .get_outgoing_channel_info(outgoing_channel_id)
            .await
    }

    async fn get_enc_private_key(&self, user_addr: Felt) -> Result<EncPrivateKey, StorageError> {
        self.inner.get_enc_private_key(user_addr).await
    }

    async fn get_auditor_public_key(&self) -> Result<Felt, StorageError> {
        self.inner.get_auditor_public_key().await
    }

    async fn get_channel_info_batch(
        &self,
        recipient_addr: Felt,
        start_index: u64,
        count: usize,
    ) -> Result<Vec<EncChannelInfo>, StorageError> {
        self.inner
            .get_channel_info_batch(recipient_addr, start_index, count)
            .await
    }

    async fn get_public_keys_batch(&self, addrs: &[Felt]) -> Result<Vec<Felt>, StorageError> {
        self.inner.get_public_keys_batch(addrs).await
    }

    async fn nullifier_exists_batch(&self, nullifiers: &[Felt]) -> Result<Vec<bool>, StorageError> {
        self.inner.nullifier_exists_batch(nullifiers).await
    }

    async fn get_notes_batch_with_block(
        &self,
        note_ids: &[Felt],
    ) -> Result<Vec<StorageResult>, StorageError> {
        if !self.enabled {
            return self.inner.get_notes_batch_with_block(note_ids).await;
        }
        let missing: Vec<Felt> = {
            let cache = self.cache();
            note_ids
                .iter()
                .filter(|note_id| !cache.notes.contains_key(note_id))
                .copied()
                .collect()
        };
        if !missing.is_empty() {
            let results = self.inner.get_notes_batch_with_block(&missing).await?;
            if results.len() != missing.len() {
                return Err(StorageError::SlotCountMismatch);
            }
            let mut cache = self.cache();
            for (note_id, result) in missing.iter().zip(results) {
                cache.notes.insert(*note_id, result);
            }
        }
        let cache = self.cache();
        note_ids
            .iter()
            .map(|note_id| {
                cache
                    .notes
                    .get(note_id)
                    .cloned()
                    .ok_or(StorageError::SlotCountMismatch)
            })
            .collect()
    }

    async fn get_public_key_with_block(
        &self,
        user_addr: Felt,
    ) -> Result<StorageResult, StorageError> {
        self.inner.get_public_key_with_block(user_addr).await
    }
}

#[async_trait]
impl<B: IViews + IEvents> IEvents for ReadAhead<'_, B> {
    async fn get_block_events(
        &self,
        block: BlockId,
    ) -> Result<Vec<PrivacyPoolEvent>, StorageError> {
        let cached = match block {
            BlockId::Number(number) => self.cache().blocks.get(&number).cloned(),
            _ => None,
        };
        if let Some(events) = cached {
            return Ok(events);
        }
        self.inner.get_block_events(block).await
    }

    async fn get_withdrawal_events(
        &self,
        address: Felt,
        from_block: BlockId,
        to_block: BlockId,
    ) -> Result<Vec<PrivacyPoolEvent>, StorageError> {
        if let Some(events) = self.cached_withdrawals(address, from_block, to_block) {
            return Ok(events);
        }
        self.inner
            .get_withdrawal_events(address, from_block, to_block)
            .await
    }

    async fn get_viewing_key_set_events(
        &self,
        user_address: Felt,
        from_block: BlockId,
        to_block: BlockId,
    ) -> Result<Vec<PrivacyPoolEvent>, StorageError> {
        self.inner
            .get_viewing_key_set_events(user_address, from_block, to_block)
            .await
    }

    fn block_id(&self) -> BlockId {
        IEvents::block_id(self.inner)
    }

    fn block_number(&self) -> u64 {
        IEvents::block_number(self.inner)
    }
}
