// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Which image holds the current bits of each EDRAM tile. The renderer draws into images, one
//! per reading of EDRAM (a holder: place, pitch, samples and bit format); there is no copy of
//! EDRAM itself. A tile's bits are current in a set of holders, or are one known word repeated
//! (a clear: `fill`). A holder about to use tiles it does not hold current takes them straight
//! from a holder that does (`Load`), or from the fill word, and only then; a holder writing
//! tiles becomes their only current copy. Bits nobody reads through another reading are never
//! copied, and a tile cleared and then claimed costs a clear of the claimer's image.
//!
//! A depth image keeps depth (word bits 31-8) and stencil (bits 7-0) apart and may hold one
//! plane of a tile without the other; a colour image holds whole words. Rules that keep every
//! needed load possible without a third copy:
//! - a colour holder loads whole words, both planes from one image (or one from an image and
//!   the other from a fill);
//! - a depth holder writing one plane of a tile whose other plane only colour holders have
//!   takes that plane too (`claim`), so one image has the whole word afterwards;
//! - a fill of one plane is refused where the other plane has only colour holders (`fill`
//!   returns those tiles, and the caller clears them through a claim).

use std::hash::Hash;

use super::TILES;
use crate::fast_hash::FastMap;

/// Parts of an EDRAM word tracked apart: a depth buffer keeps depth in bits 31-8 and stencil in
/// bits 7-0 (edram::format::DepthFormat), and a pass may use one without the other
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Planes(u8);

/// Word bits of `Planes::HIGH24`
const HIGH24_MASK: u32 = 0xFFFF_FF00;
/// Word bits of `Planes::LOW8`
const LOW8_MASK: u32 = 0x0000_00FF;

impl Planes {
    pub const NONE: Planes = Planes(0);
    /// Bits 31-8: a depth buffer's depth
    pub const HIGH24: Planes = Planes(1);
    /// Bits 7-0: a depth buffer's stencil
    pub const LOW8: Planes = Planes(2);
    pub const WORD: Planes = Planes(3);

    pub fn bits(self) -> u32 {
        self.0 as u32
    }

    /// The planes of `bits` (as `bits` gives them)
    pub fn from_bits(bits: u32) -> Planes {
        Planes((bits & 3) as u8)
    }

    pub fn contains(self, other: Planes) -> bool {
        self.0 & other.0 == other.0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn with(self, other: Planes) -> Planes {
        Planes(self.0 | other.0)
    }

    pub fn without(self, other: Planes) -> Planes {
        Planes(self.0 & !other.0)
    }

    pub fn common(self, other: Planes) -> Planes {
        Planes(self.0 & other.0)
    }

    /// The word bits of these planes
    pub fn mask(self) -> u32 {
        let high = if self.contains(Planes::HIGH24) {
            HIGH24_MASK
        } else {
            0
        };
        let low = if self.contains(Planes::LOW8) {
            LOW8_MASK
        } else {
            0
        };
        high | low
    }

    /// The single planes in this set
    fn each(self) -> impl Iterator<Item = Planes> {
        SINGLE_PLANES
            .into_iter()
            .filter(move |&plane| self.contains(plane))
    }

    /// The other single plane
    fn other(self) -> Planes {
        Planes::WORD.without(self)
    }
}

const SINGLE_PLANES: [Planes; 2] = [Planes::HIGH24, Planes::LOW8];

/// How a claim uses its tiles: the planes it uses, those of them it writes, and whether its
/// image keeps the planes apart (a depth image's depth and stencil aspects; a colour image
/// holds whole words)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    pub planes: Planes,
    pub written: Planes,
    pub apart: bool,
}

impl Access {
    /// Whole words (a colour image)
    pub fn word(write: bool) -> Access {
        Access {
            planes: Planes::WORD,
            written: if write { Planes::WORD } else { Planes::NONE },
            apart: false,
        }
    }

    /// Whole words, of which a draw changes only the bits of `written` (a colour image whose
    /// other channels are masked off): who holds the rest of the word keeps it current
    pub fn word_changing(written: Planes) -> Access {
        Access {
            planes: Planes::WORD,
            written,
            apart: false,
        }
    }

    /// `planes` of the words, `written` of them written, kept apart (a depth image)
    pub fn planes(planes: Planes, written: Planes) -> Access {
        Access {
            planes: planes.with(written),
            written,
            apart: true,
        }
    }
}

/// `planes` of `tiles` to bring into `to`'s image before it uses them: the planes
/// `image_planes` from `image`'s image, the rest of `planes` from the bits of `fill`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Load<H> {
    pub to: H,
    pub tiles: Vec<u32>,
    pub planes: Planes,
    pub image: Option<H>,
    pub image_planes: Planes,
    /// The word every sample's filled planes take (bits of the other planes zero)
    pub fill: u32,
}

/// What a claim takes first
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim<H> {
    /// In order
    pub loads: Vec<Load<H>>,
    /// Tiles whose bits no image could give (the rules above broken: a holder forgotten while
    /// it alone held them). Never expected; the caller reports them
    pub lost: Vec<u32>,
}

impl<H> Default for Claim<H> {
    fn default() -> Self {
        Claim {
            loads: Vec::new(),
            lost: Vec::new(),
        }
    }
}

impl<H> Claim<H> {
    pub fn is_empty(&self) -> bool {
        self.loads.is_empty() && self.lost.is_empty()
    }
}

/// Holders a plane of a tile is current in at most; one more drops the oldest (it only loads
/// again when it next claims the tile)
const SET_SLOTS: usize = 4;
/// No holder
const EMPTY: u16 = u16::MAX;

/// Holder slots, oldest first
#[derive(Clone, Copy, PartialEq, Eq)]
struct Set([u16; SET_SLOTS]);

impl Set {
    const NONE: Set = Set([EMPTY; SET_SLOTS]);

    fn only(slot: u16) -> Set {
        let mut set = Set::NONE;
        set.0[0] = slot;
        set
    }

    fn has(&self, slot: u16) -> bool {
        self.0.contains(&slot)
    }

    fn slots(&self) -> impl Iterator<Item = u16> + '_ {
        self.0.iter().copied().filter(|&slot| slot != EMPTY)
    }

    fn is_empty(&self) -> bool {
        self.0[0] == EMPTY
    }

    fn add(&mut self, slot: u16) {
        if self.has(slot) {
            return;
        }
        if let Some(free) = self.0.iter_mut().find(|s| **s == EMPTY) {
            *free = slot;
            return;
        }
        self.0.rotate_left(1);
        self.0[SET_SLOTS - 1] = slot;
    }

    fn remove(&mut self, slot: u16) {
        let mut kept = Set::NONE;
        for (place, other) in self.slots().filter(|&other| other != slot).enumerate() {
            kept.0[place] = other;
        }
        *self = kept;
    }
}

/// What holds a plane of a tile
#[derive(Clone, Copy, PartialEq, Eq)]
enum Content {
    /// Every word's bits of the plane are these (within the plane's mask)
    Filled(u32),
    Held(Set),
}

/// A tile's two planes: HIGH24, LOW8
#[derive(Clone, Copy, PartialEq, Eq)]
struct Tile([Content; 2]);

fn plane_index(plane: Planes) -> usize {
    match plane {
        Planes::HIGH24 => 0,
        Planes::LOW8 => 1,
        _ => unreachable!("one plane at a time"),
    }
}

impl Tile {
    fn plane(&self, plane: Planes) -> Content {
        self.0[plane_index(plane)]
    }

    fn plane_mut(&mut self, plane: Planes) -> &mut Content {
        &mut self.0[plane_index(plane)]
    }

    fn held_by(&self, plane: Planes, slot: u16) -> bool {
        matches!(self.plane(plane), Content::Held(set) if set.has(slot))
    }
}

struct Owner<H> {
    holder: H,
    /// Its image keeps the planes apart (`Access::apart`)
    apart: bool,
    /// Its last claim of a span (`Tiles::claim_span`)
    settled: Option<Settled>,
    /// The first and last of its tiles that changed hands since: the part of the settled
    /// span its next claim walks
    changed: Option<(u32, u32)>,
}

impl<H> Owner<H> {
    /// Whether its last claim of a span covers `asked` (a span that wraps round EDRAM is
    /// never settled)
    fn is_settled_for(&self, asked: &Settled) -> bool {
        asked.first + asked.count <= TILES && self.settled.is_some_and(|settled| settled.has(asked))
    }
}

/// A span of tiles a holder has claimed with `access`
#[derive(Clone, Copy, PartialEq, Eq)]
struct Settled {
    first: u32,
    count: u32,
    access: Access,
}

impl Settled {
    /// Whether a holder settled so has all `asked` asks for: its tiles, planes and writes
    fn has(&self, asked: &Settled) -> bool {
        asked.first >= self.first
            && asked.first + asked.count <= self.first + self.count
            && self.access.apart == asked.access.apart
            && self.access.planes.contains(asked.access.planes)
            && self.access.written.contains(asked.access.written)
    }
}

/// What a claim made of a tile in the state `before`, with `skipped` planes overwritten whole
#[derive(Clone, Copy)]
struct Outcome {
    before: Tile,
    skipped: Planes,
    after: Tile,
    lost: bool,
}

/// Where a plane of a tile comes from for a load
#[derive(Clone, Copy, PartialEq, Eq)]
enum From {
    Fill(u32),
    Image(u16),
}

/// A load's source: the image and its planes, the fill bits of the other planes
#[derive(Clone, Copy, PartialEq, Eq)]
struct Source {
    planes: Planes,
    image: Option<u16>,
    image_planes: Planes,
    fill: u32,
}

type Group = (u16, Source, Vec<u32>);

/// Tiles grouped by destination slot and source. The loads that gather a word into one image
/// for the claim to take from (`gather`) all come before the claim's own (`add`): a claim's
/// own load may read what a gathering load of the same tile wrote, never the other way
#[derive(Default)]
struct Groups {
    gathered: Vec<Group>,
    own: Vec<Group>,
    /// The groups the tile being claimed went into (`Put`): the next tile in the same state
    /// goes into the same ones (`again`)
    puts: Vec<Put>,
}

/// A group a tile was put into: whether a gathering one, and its place among those
type Put = (bool, usize);

impl Groups {
    fn put(groups: &mut Vec<Group>, to: u16, source: Source, tile: u32) -> usize {
        match groups
            .iter()
            .position(|(slot, same, _)| *slot == to && *same == source)
        {
            Some(index) => {
                groups[index].2.push(tile);
                index
            }
            None => {
                groups.push((to, source, vec![tile]));
                groups.len() - 1
            }
        }
    }

    fn add(&mut self, to: u16, source: Source, tile: u32) {
        let index = Self::put(&mut self.own, to, source, tile);
        self.puts.push((false, index));
    }

    fn gather(&mut self, to: u16, source: Source, tile: u32) {
        let index = Self::put(&mut self.gathered, to, source, tile);
        self.puts.push((true, index));
    }

    /// `tile` into the groups another tile went into
    fn again(&mut self, puts: &[Put], tile: u32) {
        for &(gathered, index) in puts {
            let groups = if gathered {
                &mut self.gathered
            } else {
                &mut self.own
            };
            groups[index].2.push(tile);
        }
    }

    /// `tiles` into the groups the last tile went into
    fn again_all(&mut self, tiles: std::ops::Range<u32>) {
        for &(gathered, index) in &self.puts {
            let groups = if gathered {
                &mut self.gathered
            } else {
                &mut self.own
            };
            groups[index].2.extend(tiles.clone());
        }
    }

    fn in_order(self) -> impl Iterator<Item = Group> {
        self.gathered.into_iter().chain(self.own)
    }
}

pub struct Tiles<H> {
    tiles: Vec<Tile>,
    slots: FastMap<H, u16>,
    owners: Vec<Option<Owner<H>>>,
}

impl<H: Copy + Eq + Hash> Default for Tiles<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: Copy + Eq + Hash> Tiles<H> {
    /// EDRAM as it starts: zeros everywhere, no holders
    pub fn new() -> Self {
        Self {
            tiles: vec![Tile([Content::Filled(0); 2]); TILES as usize],
            slots: FastMap::default(),
            owners: Vec::new(),
        }
    }

    fn slot(&mut self, holder: H, apart: bool) -> u16 {
        if let Some(&slot) = self.slots.get(&holder) {
            return slot;
        }
        let owner = Some(Owner {
            holder,
            apart,
            settled: None,
            changed: None,
        });
        let slot = match self.owners.iter().position(Option::is_none) {
            Some(free) => {
                self.owners[free] = owner;
                free
            }
            None => {
                self.owners.push(owner);
                self.owners.len() - 1
            }
        };
        assert!(slot < EMPTY as usize, "EDRAM holders past the slot range");
        self.slots.insert(holder, slot as u16);
        slot as u16
    }

    fn is_apart(&self, slot: u16) -> bool {
        self.owners[slot as usize]
            .as_ref()
            .is_some_and(|owner| owner.apart)
    }

    fn holder_of(&self, slot: u16) -> H {
        self.owners[slot as usize]
            .as_ref()
            .expect("a holder of a tile has a slot")
            .holder
    }

    /// Whether `holder` holds `planes` of every tile of `tiles` current (a claim reading them
    /// would load nothing)
    pub fn holds(&self, holder: H, tiles: impl IntoIterator<Item = u32>, planes: Planes) -> bool {
        let Some(&slot) = self.slots.get(&holder) else {
            return false;
        };
        tiles.into_iter().all(|tile| {
            let state = &self.tiles[(tile % TILES) as usize];
            planes.each().all(|plane| state.held_by(plane, slot))
        })
    }

    /// `claim` of the `count` tiles from `first` on (wrapping round EDRAM). A pass claims its
    /// surfaces at every draw that asks for more than the pass has: a span the holder has
    /// claimed before (or a part of it, for no more planes) is walked only from the first to
    /// the last of its tiles that changed hands since, and not at all when none did
    pub fn claim_span(
        &mut self,
        holder: H,
        (first, count): (u32, u32),
        access: Access,
        whole: &[u32],
        overwritten: Planes,
    ) -> Claim<H> {
        let slot = self.slot(holder, access.apart);
        let asked = Settled {
            first,
            count,
            access,
        };
        let owner = self.owners[slot as usize].as_ref().expect("just given");
        let (settled, changed) = (owner.settled, owner.changed);
        let wraps = first + count > TILES;
        let within = owner.is_settled_for(&asked);
        // What the holder is settled for afterwards, when not what it was
        let mut narrowed = None;
        let (claim, left_changed) = match (within, changed) {
            (true, None) => return Claim::default(),
            (true, Some((low, high))) => {
                let (from, to) = (low.max(first), high.min(first + count - 1));
                let claim = if whole.is_empty() {
                    self.claim_row(holder, (from, to.saturating_add(1)), access)
                } else {
                    self.claim(
                        holder,
                        from..to.saturating_add(1),
                        access,
                        whole,
                        overwritten,
                    )
                };
                // All that changed is walked: nothing is owed. Walked for less than the
                // settled claim's planes, the holder is settled for what was asked only (kept
                // owed, the same tiles were walked again at every such claim)
                let all = from <= low && high <= to;
                if all && settled.is_some_and(|settled| settled.access != access) {
                    narrowed = Some(asked);
                }
                (claim, (!all).then_some((low, high)))
            }
            (false, _) if whole.is_empty() && !wraps => {
                (self.claim_row(holder, (first, first + count), access), None)
            }
            (false, _) => {
                let tiles = (0..count.min(TILES)).map(|index| first.wrapping_add(index));
                (self.claim(holder, tiles, access, whole, overwritten), None)
            }
        };
        let owner = self.owners[slot as usize].as_mut().expect("just given");
        if !claim.lost.is_empty() {
            owner.settled = None;
        } else if !within {
            owner.settled = Some(asked);
        } else if narrowed.is_some() {
            owner.settled = narrowed;
        }
        owner.changed = left_changed;
        claim
    }

    /// Whether `claim_span` of the same would find nothing to do: the holder's last claim
    /// covers it, and none of its tiles has changed hands since. A caller that remembers a
    /// claim (an open rendering pass) asks this instead of claiming again
    pub fn stands(&self, holder: H, (first, count): (u32, u32), access: Access) -> bool {
        let asked = Settled {
            first,
            count,
            access,
        };
        self.slots
            .get(&holder)
            .and_then(|&slot| self.owners[slot as usize].as_ref())
            .is_some_and(|owner| owner.changed.is_none() && owner.is_settled_for(&asked))
    }

    /// `holder` is about to use `access.planes` of `tiles`, writing `access.written`: what it
    /// loads first. Afterwards it holds those planes current; written, it alone does.
    /// On the tiles of `whole`, the planes `overwritten` (of `access.written`) are written at
    /// every sample before anything reads them, and are not loaded
    pub fn claim(
        &mut self,
        holder: H,
        tiles: impl IntoIterator<Item = u32>,
        access: Access,
        whole: &[u32],
        overwritten: Planes,
    ) -> Claim<H> {
        let slot = self.slot(holder, access.apart);
        let mut is_whole = [false; TILES as usize];
        for &tile in whole {
            is_whole[(tile % TILES) as usize] = true;
        }
        let overwritten = overwritten.common(access.written);
        let mut groups = Groups::default();
        let mut lost = Vec::new();
        // What a tile comes to depends on its own state alone: runs of tiles in one state
        // (a surface's rows held by one image, or cleared) take the first one's outcome
        let mut run: Option<Outcome> = None;
        let mut run_puts: Vec<Put> = Vec::new();
        // The lowest and highest tile of the run
        let mut run_tiles = (0, 0);
        for tile in tiles {
            let tile = tile % TILES;
            let skipped = if is_whole[tile as usize] {
                overwritten
            } else {
                Planes::NONE
            };
            let before = self.tiles[tile as usize];
            if let Some(same) = run.filter(|run| run.before == before && run.skipped == skipped) {
                groups.again(&run_puts, tile);
                run_tiles = (run_tiles.0.min(tile), run_tiles.1.max(tile));
                self.tiles[tile as usize] = same.after;
                if same.lost {
                    lost.push(tile);
                }
                continue;
            }
            if let Some(ended) = run {
                self.unsettle(ended.before, ended.after, run_tiles);
            }
            run_tiles = (tile, tile);
            let outcome = self.claim_tile(slot, tile, access, skipped, &mut groups);
            if outcome.lost {
                lost.push(tile);
            }
            run = Some(outcome);
            run_puts.clone_from(&groups.puts);
        }
        if let Some(ended) = run {
            self.unsettle(ended.before, ended.after, run_tiles);
        }
        self.claimed(groups, lost)
    }

    /// `claim` of the tiles from `first` up to `end` (no wrapping) with none overwritten
    /// whole: after a run's first tile, the tiles in its state are found and set together
    /// (a surface's rows are mostly in one state: hundreds of tiles a claim, tens of claims
    /// a frame)
    fn claim_row(&mut self, holder: H, (first, end): (u32, u32), access: Access) -> Claim<H> {
        let slot = self.slot(holder, access.apart);
        let mut groups = Groups::default();
        let mut lost = Vec::new();
        let mut tile = first;
        while tile < end {
            let outcome = self.claim_tile(slot, tile, access, Planes::NONE, &mut groups);
            let rest = &mut self.tiles[tile as usize + 1..end as usize];
            let alike = rest
                .iter()
                .take_while(|other| **other == outcome.before)
                .count();
            rest[..alike].fill(outcome.after);
            let last = tile + alike as u32;
            groups.again_all(tile + 1..last + 1);
            if outcome.lost {
                lost.extend(tile..last + 1);
            }
            self.unsettle(outcome.before, outcome.after, (tile, last));
            tile = last + 1;
        }
        self.claimed(groups, lost)
    }

    /// The first tile of a run: what `slot` loads of it for `access` goes into `groups`
    /// (`groups.puts` names where), and the tile takes its new state
    fn claim_tile(
        &mut self,
        slot: u16,
        tile: u32,
        access: Access,
        skipped: Planes,
        groups: &mut Groups,
    ) -> Outcome {
        let before = self.tiles[tile as usize];
        groups.puts.clear();
        let wanted = self.wanted(slot, tile, access, skipped);
        let lost = !wanted.is_empty() && !self.load(slot, tile, wanted, skipped, groups);
        let state = &mut self.tiles[tile as usize];
        for plane in access.written.each() {
            *state.plane_mut(plane) = Content::Held(Set::only(slot));
        }
        Outcome {
            before,
            skipped,
            after: *state,
            lost,
        }
    }

    fn claimed(&self, groups: Groups, lost: Vec<u32>) -> Claim<H> {
        let loads = groups
            .in_order()
            .map(|(to, source, tiles)| Load {
                to: self.holder_of(to),
                tiles,
                planes: source.planes,
                image: source.image.map(|image| self.holder_of(image)),
                image_planes: source.image_planes,
                fill: source.fill,
            })
            .collect();
        Claim { loads, lost }
    }

    /// Tiles between the two of `tiles` went from `before` to `after`: the holders of their
    /// planes that changed walk them at their next claim
    fn unsettle(&mut self, before: Tile, after: Tile, tiles: (u32, u32)) {
        for (was, is) in before.0.iter().zip(&after.0) {
            let Content::Held(set) = was else {
                continue;
            };
            if was == is {
                continue;
            }
            for holder in set.slots() {
                if let Some(owner) = self.owners[holder as usize].as_mut() {
                    owner.changed = Some(match owner.changed {
                        Some((low, high)) => (low.min(tiles.0), high.max(tiles.1)),
                        None => tiles,
                    });
                }
            }
        }
    }

    /// The planes of `tile` the holder in `slot` loads for `access`, `skipped` of them being
    /// overwritten whole
    fn wanted(&self, slot: u16, tile: u32, access: Access, skipped: Planes) -> Planes {
        let state = &self.tiles[tile as usize];
        let stale = |planes: Planes| {
            planes
                .each()
                .filter(|&plane| !state.held_by(plane, slot))
                .fold(Planes::NONE, Planes::with)
        };
        if !access.apart {
            // Whole words or nothing: a colour image cannot take one plane
            return if skipped == Planes::WORD || stale(access.planes).is_empty() {
                Planes::NONE
            } else {
                Planes::WORD
            };
        }
        let mut wanted = stale(access.planes.without(skipped));
        // One plane written where only colour holders have the other: taken too, so that this
        // image has the whole word (module rules)
        for plane in access.written.each() {
            let other = plane.other();
            if access.written.contains(other) || state.held_by(other, slot) {
                continue;
            }
            let colour_only = match state.plane(other) {
                Content::Filled(_) => false,
                Content::Held(set) => !set.slots().any(|holder| self.is_apart(holder)),
            };
            if colour_only {
                wanted = wanted.with(other);
            }
        }
        wanted
    }

    /// Where `plane` of `tile` comes from for the holder in `slot`: an image other than its
    /// own, `preferred` when that one has it
    fn from(&self, slot: u16, tile: u32, plane: Planes, preferred: Option<u16>) -> Option<From> {
        match self.tiles[tile as usize].plane(plane) {
            Content::Filled(bits) => Some(From::Fill(bits)),
            Content::Held(set) => preferred
                .filter(|&image| image != slot && set.has(image))
                .or_else(|| set.slots().find(|&image| image != slot))
                .map(From::Image),
        }
    }

    /// Queues the loads that bring `wanted` planes of `tile` into `slot`'s image and marks
    /// them current there; `skipped` planes are about to be overwritten whole. False when no
    /// image could give them
    fn load(
        &mut self,
        slot: u16,
        tile: u32,
        wanted: Planes,
        skipped: Planes,
        groups: &mut Groups,
    ) -> bool {
        if wanted != Planes::WORD {
            let Some(from) = self.from(slot, tile, wanted, None) else {
                return false;
            };
            // The image that gives the depth has the stencil too, not current here: both in
            // the one load, not a second load when the pass after a depth-only one tests it
            let state = &self.tiles[tile as usize];
            if let (true, From::Image(image)) = (wanted == Planes::HIGH24, from) {
                let low = Planes::LOW8;
                if !skipped.contains(low) && !state.held_by(low, slot) && state.held_by(low, image)
                {
                    let source = Source {
                        planes: Planes::WORD,
                        image: Some(image),
                        image_planes: Planes::WORD,
                        fill: 0,
                    };
                    groups.add(slot, source, tile);
                    self.add_holder(slot, tile, Planes::WORD);
                    return true;
                }
            }
            groups.add(slot, source_of(wanted, from), tile);
            self.add_holder(slot, tile, wanted);
            return true;
        }
        let Some(high) = self.from(slot, tile, Planes::HIGH24, None) else {
            return false;
        };
        let preferred = match high {
            From::Image(image) => Some(image),
            From::Fill(_) => None,
        };
        let Some(mut low) = self.from(slot, tile, Planes::LOW8, preferred) else {
            return false;
        };
        let mut high = high;
        // The low plane's image may hold the high plane too
        if let (From::Image(a), From::Image(b)) = (high, low) {
            if a != b && self.tiles[tile as usize].held_by(Planes::HIGH24, b) {
                high = low;
            }
        }
        if let (From::Image(a), From::Image(b)) = (high, low) {
            if a != b {
                // Two images, one plane each: a depth one takes the other's plane first
                let (collector, plane, giver) = if self.is_apart(a) {
                    (a, Planes::LOW8, b)
                } else if self.is_apart(b) {
                    (b, Planes::HIGH24, a)
                } else {
                    return false;
                };
                groups.gather(collector, source_of(plane, From::Image(giver)), tile);
                self.add_holder(collector, tile, plane);
                high = From::Image(collector);
                low = From::Image(collector);
            }
        }
        let source = match (high, low) {
            (From::Image(image), From::Image(_)) => Source {
                planes: Planes::WORD,
                image: Some(image),
                image_planes: Planes::WORD,
                fill: 0,
            },
            (From::Image(image), From::Fill(bits)) => Source {
                planes: Planes::WORD,
                image: Some(image),
                image_planes: Planes::HIGH24,
                fill: bits & LOW8_MASK,
            },
            (From::Fill(bits), From::Image(image)) => Source {
                planes: Planes::WORD,
                image: Some(image),
                image_planes: Planes::LOW8,
                fill: bits & HIGH24_MASK,
            },
            (From::Fill(high), From::Fill(low)) => Source {
                planes: Planes::WORD,
                image: None,
                image_planes: Planes::NONE,
                fill: high & HIGH24_MASK | low & LOW8_MASK,
            },
        };
        groups.add(slot, source, tile);
        self.add_holder(slot, tile, Planes::WORD);
        true
    }

    fn add_holder(&mut self, slot: u16, tile: u32, planes: Planes) {
        let state = &mut self.tiles[tile as usize];
        for plane in planes.each() {
            match state.plane_mut(plane) {
                Content::Held(set) => set.add(slot),
                content => *content = Content::Held(Set::only(slot)),
            }
        }
    }

    /// Every word of `tiles` takes the bits of `word` in `planes` (a clear of whole tiles): no
    /// image is written, and whoever claims the tiles next clears its own. Returns the tiles
    /// refused: one plane filled where only colour holders have the other (module rules); the
    /// caller clears those through a claim
    pub fn fill(
        &mut self,
        tiles: impl IntoIterator<Item = u32>,
        planes: Planes,
        word: u32,
    ) -> Vec<u32> {
        let mut refused = Vec::new();
        if planes.is_empty() {
            return refused;
        }
        // What a tile comes to depends on its own state alone: a run of tiles in one state
        // (a clear covers hundreds held by one image) takes the first one's outcome. `after`
        // is None for a tile refused
        let mut run: Option<(Tile, Option<Tile>, (u32, u32))> = None;
        for tile in tiles {
            let tile = tile % TILES;
            let before = self.tiles[tile as usize];
            if let Some((run_before, after, reach)) = &mut run {
                if *run_before == before {
                    match after {
                        Some(after) => self.tiles[tile as usize] = *after,
                        None => refused.push(tile),
                    }
                    *reach = (reach.0.min(tile), reach.1.max(tile));
                    continue;
                }
            }
            if let Some((run_before, Some(after), reach)) = run {
                self.unsettle(run_before, after, reach);
            }
            let after = self.filled_from(before, planes, word);
            match after {
                Some(after) => self.tiles[tile as usize] = after,
                None => refused.push(tile),
            }
            run = Some((before, after, (tile, tile)));
        }
        if let Some((run_before, Some(after), reach)) = run {
            self.unsettle(run_before, after, reach);
        }
        refused
    }

    /// `fill` of the `count` tiles from `first` on (wrapping round EDRAM): the end of each
    /// run of tiles in one state is found and the run set at once (a clear of a whole
    /// surface is hundreds of tiles in one or two states)
    pub fn fill_span(&mut self, (first, count): (u32, u32), planes: Planes, word: u32) -> Vec<u32> {
        let end = first + count;
        if end > TILES {
            let tiles = (0..count.min(TILES)).map(|index| first.wrapping_add(index));
            return self.fill(tiles, planes, word);
        }
        let mut refused = Vec::new();
        if planes.is_empty() {
            return refused;
        }
        let mut tile = first;
        while tile < end {
            let before = self.tiles[tile as usize];
            let after = self.filled_from(before, planes, word);
            let rest = &mut self.tiles[tile as usize..end as usize];
            let alike = rest.iter().take_while(|other| **other == before).count();
            let last = tile + alike as u32 - 1;
            match after {
                Some(after) => {
                    rest[..alike].fill(after);
                    self.unsettle(before, after, (tile, last));
                }
                None => refused.extend(tile..=last),
            }
            tile = last + 1;
        }
        refused
    }

    /// A tile in state `before` with `planes` filled with `word`; None when the fill is
    /// refused: one plane filled where only colour holders have the other
    fn filled_from(&self, before: Tile, planes: Planes, word: u32) -> Option<Tile> {
        let colour_only = planes != Planes::WORD
            && match before.plane(planes.other()) {
                Content::Filled(_) => false,
                Content::Held(set) => !set.slots().any(|holder| self.is_apart(holder)),
            };
        if colour_only {
            return None;
        }
        let mut after = before;
        for plane in planes.each() {
            *after.plane_mut(plane) = Content::Filled(word & plane.mask());
        }
        Some(after)
    }

    /// The fill word of `tile` when both its planes are filled
    pub fn filled(&self, tile: u32) -> Option<u32> {
        let state = &self.tiles[(tile % TILES) as usize];
        match (state.plane(Planes::HIGH24), state.plane(Planes::LOW8)) {
            (Content::Filled(high), Content::Filled(low)) => Some(high | low),
            _ => None,
        }
    }

    /// The tiles with a plane only `holder` holds: its image cannot go while there are any
    pub fn sole_tiles(&self, holder: H) -> Vec<u32> {
        let Some(&slot) = self.slots.get(&holder) else {
            return Vec::new();
        };
        let sole = |content: Content| content == Content::Held(Set::only(slot));
        (0..TILES)
            .filter(|&tile| {
                self.tiles[tile as usize]
                    .0
                    .iter()
                    .any(|&content| sole(content))
            })
            .collect()
    }

    /// `holder`'s image is gone. The planes it alone held read as zeros from now on; the
    /// number of such tile planes is returned for the caller to report (`sole_tiles` first
    /// says whether there are any)
    pub fn forget(&mut self, holder: H) -> usize {
        let Some(slot) = self.slots.remove(&holder) else {
            return 0;
        };
        self.owners[slot as usize] = None;
        let mut orphaned = 0;
        for tile in &mut self.tiles {
            for content in &mut tile.0 {
                let Content::Held(set) = content else {
                    continue;
                };
                if !set.has(slot) {
                    continue;
                }
                set.remove(slot);
                if set.is_empty() {
                    *content = Content::Filled(0);
                    orphaned += 1;
                }
            }
        }
        orphaned
    }
}

fn source_of(plane: Planes, from: From) -> Source {
    match from {
        From::Image(image) => Source {
            planes: plane,
            image: Some(image),
            image_planes: plane,
            fill: 0,
        },
        From::Fill(bits) => Source {
            planes: plane,
            image: None,
            image_planes: Planes::NONE,
            fill: bits & plane.mask(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLOUR_A: u32 = 1;
    const COLOUR_B: u32 = 2;
    const DEPTH_A: u32 = 10;
    const DEPTH_B: u32 = 11;

    fn write() -> Access {
        Access::word(true)
    }

    fn read() -> Access {
        Access::word(false)
    }

    fn claim(
        tiles: &mut Tiles<u32>,
        holder: u32,
        range: std::ops::Range<u32>,
        access: Access,
    ) -> Claim<u32> {
        tiles.claim(holder, range, access, &[], Planes::NONE)
    }

    fn fill_load(to: u32, tiles: Vec<u32>, planes: Planes, fill: u32) -> Load<u32> {
        Load {
            to,
            tiles,
            planes,
            image: None,
            image_planes: Planes::NONE,
            fill,
        }
    }

    fn image_load(to: u32, tiles: Vec<u32>, planes: Planes, image: u32) -> Load<u32> {
        Load {
            to,
            tiles,
            planes,
            image: Some(image),
            image_planes: planes,
            fill: 0,
        }
    }

    #[test]
    fn a_first_claim_takes_edrams_zeros_as_a_fill() {
        let mut tiles = Tiles::new();
        let claim = claim(&mut tiles, COLOUR_A, 0..3, write());
        assert_eq!(
            claim.loads,
            [fill_load(COLOUR_A, vec![0, 1, 2], Planes::WORD, 0)]
        );
        assert!(claim.lost.is_empty());
    }

    /// Fable II's scene depth takes its clear from another depth image: depth for the first
    /// pass, stencil for the next. That was two loads of the whole surface every frame
    #[test]
    fn one_plane_from_an_image_brings_its_other_plane_along() {
        let mut tiles = Tiles::new();
        let both = Access::planes(Planes::WORD, Planes::WORD);
        claim(&mut tiles, DEPTH_A, 0..2, both);
        let depth_only = Access::planes(Planes::HIGH24, Planes::HIGH24);
        let first = claim(&mut tiles, DEPTH_B, 0..2, depth_only);
        assert_eq!(
            first.loads,
            [image_load(DEPTH_B, vec![0, 1], Planes::WORD, DEPTH_A)]
        );
        assert!(claim(&mut tiles, DEPTH_B, 0..2, both).is_empty());
    }

    /// A pass claims its surfaces again at every draw that asks for more than it has: 70
    /// claims a frame in Fable II, each walking up to 1260 tiles, cost the phone 0.6 ms a
    /// frame. A span claimed again while nothing changed is not walked
    #[test]
    fn a_span_claimed_again_is_settled_until_something_changes() {
        let mut tiles = Tiles::new();
        let first = tiles.claim_span(COLOUR_A, (10, 4), write(), &[], Planes::NONE);
        assert_eq!(
            first.loads,
            [fill_load(COLOUR_A, vec![10, 11, 12, 13], Planes::WORD, 0)]
        );
        let settled = |tiles: &Tiles<u32>| {
            let owner = tiles.owners[tiles.slots[&COLOUR_A] as usize]
                .as_ref()
                .unwrap();
            owner.settled.is_some() && owner.changed.is_none()
        };
        assert!(settled(&tiles));
        assert!(tiles
            .claim_span(COLOUR_A, (10, 4), write(), &[], Planes::NONE)
            .is_empty());
        // Another holder's claim of other tiles leaves it settled
        claim(&mut tiles, COLOUR_B, 20..24, write());
        assert!(settled(&tiles));
        // Another holder takes one of the tiles: the span is walked again and loads it back
        claim(&mut tiles, COLOUR_B, 12..13, write());
        assert!(!settled(&tiles));
        let back = tiles.claim_span(COLOUR_A, (10, 4), write(), &[], Planes::NONE);
        assert_eq!(
            back.loads,
            [image_load(COLOUR_A, vec![12], Planes::WORD, COLOUR_B)]
        );
        // A fill of a tile changes it too
        tiles.fill([11], Planes::WORD, 0x55);
        assert!(!settled(&tiles));
        let filled = tiles.claim_span(COLOUR_A, (10, 4), write(), &[], Planes::NONE);
        assert_eq!(
            filled.loads,
            [fill_load(COLOUR_A, vec![11], Planes::WORD, 0x55)]
        );
        // A longer span is another claim
        let longer = tiles.claim_span(COLOUR_A, (10, 5), write(), &[], Planes::NONE);
        assert_eq!(
            longer.loads,
            [fill_load(COLOUR_A, vec![14], Planes::WORD, 0)]
        );
        // A part of the span that leaves the changed tile out loads nothing, and the whole
        // span still finds it afterwards
        claim(&mut tiles, COLOUR_B, 14..15, write());
        assert!(tiles
            .claim_span(COLOUR_A, (10, 2), write(), &[], Planes::NONE)
            .is_empty());
        let whole = tiles.claim_span(COLOUR_A, (10, 5), write(), &[], Planes::NONE);
        assert_eq!(
            whole.loads,
            [image_load(COLOUR_A, vec![14], Planes::WORD, COLOUR_B)]
        );
        assert!(settled(&tiles));
    }

    /// A depth image settled for both planes is settled for one; walked for one plane after
    /// a change, it still owes the other
    #[test]
    fn a_span_settled_for_both_planes_keeps_its_change_for_the_other_plane() {
        let mut tiles = Tiles::new();
        let both = Access::planes(Planes::WORD, Planes::WORD);
        let depth = Access::planes(Planes::HIGH24, Planes::HIGH24);
        tiles.claim_span(DEPTH_A, (0, 4), both, &[], Planes::NONE);
        assert!(tiles
            .claim_span(DEPTH_A, (0, 4), depth, &[], Planes::NONE)
            .is_empty());
        claim(&mut tiles, DEPTH_B, 2..3, both);
        // The image that gives the depth gives its stencil in the same load
        let first = tiles.claim_span(DEPTH_A, (0, 4), depth, &[], Planes::NONE);
        assert_eq!(
            first.loads,
            [image_load(DEPTH_A, vec![2], Planes::WORD, DEPTH_B)]
        );
        // Nothing is owed for the depth plane: the same claim again walks nothing
        let owner = |tiles: &Tiles<u32>| {
            let owner = tiles.owners[tiles.slots[&DEPTH_A] as usize]
                .as_ref()
                .unwrap();
            (owner.settled.map(|settled| settled.access), owner.changed)
        };
        assert_eq!(owner(&tiles), (Some(depth), None));
        assert!(tiles
            .claim_span(DEPTH_A, (0, 4), depth, &[], Planes::NONE)
            .is_empty());
        // Writing both planes again takes the tile from the other image alone
        tiles.claim_span(DEPTH_A, (0, 4), both, &[], Planes::NONE);
        assert!(!tiles.holds(DEPTH_B, 2..3, Planes::WORD));
        assert!(tiles.holds(DEPTH_A, 0..4, Planes::WORD));
        assert_eq!(owner(&tiles), (Some(both), None));
    }

    /// Runs of tiles in one state take the first tile's outcome (`Outcome`): the same loads
    /// and holders as tile by tile, across states that differ and gathering loads
    #[test]
    fn runs_of_tiles_in_one_state_come_out_as_tile_by_tile() {
        let prepare = |tiles: &mut Tiles<u32>| {
            let both = Access::planes(Planes::WORD, Planes::WORD);
            claim(tiles, DEPTH_A, 0..8, both);
            claim(tiles, COLOUR_A, 2..4, write());
            // Depth of one image, stencil of another: gathered before a colour read
            tiles.claim(
                DEPTH_B,
                4..6,
                Access::planes(Planes::HIGH24, Planes::HIGH24),
                &[4, 5],
                Planes::HIGH24,
            );
            tiles.fill([6], Planes::WORD, 0x1234_5678);
        };
        let mut together = Tiles::new();
        prepare(&mut together);
        let whole = claim(&mut together, COLOUR_B, 0..8, read());
        let mut apart = Tiles::new();
        prepare(&mut apart);
        let mut one_by_one: Vec<Load<u32>> = Vec::new();
        for tile in 0..8 {
            for load in claim(&mut apart, COLOUR_B, tile..tile + 1, read()).loads {
                match one_by_one.iter_mut().find(|other| {
                    (
                        other.to,
                        other.image,
                        other.planes,
                        other.image_planes,
                        other.fill,
                    ) == (
                        load.to,
                        load.image,
                        load.planes,
                        load.image_planes,
                        load.fill,
                    )
                }) {
                    Some(other) => other.tiles.extend(load.tiles),
                    None => one_by_one.push(load),
                }
            }
        }
        let sorted = |mut loads: Vec<Load<u32>>| {
            loads.sort_by_key(|load| (load.to, load.image, load.planes.bits(), load.tiles[0]));
            loads
        };
        // A span claim finds each run's end and sets its tiles together (`claim_row`)
        let mut spanned = Tiles::new();
        prepare(&mut spanned);
        let span = spanned.claim_span(COLOUR_B, (0, 8), read(), &[], Planes::NONE);
        assert_eq!(sorted(span.loads), sorted(one_by_one.clone()));
        assert!(spanned.tiles == apart.tiles);
        assert_eq!(sorted(whole.loads), sorted(one_by_one));
        assert!(together.tiles == apart.tiles);
        assert!(together.holds(COLOUR_B, 0..8, Planes::WORD));
    }

    /// A fill over runs of tiles in one state leaves what a fill tile by tile leaves, refuses
    /// the same tiles, and has the same holders walk their tiles again
    #[test]
    fn a_fill_over_runs_comes_out_as_tile_by_tile() {
        let prepare = |tiles: &mut Tiles<u32>| {
            let both = Access::planes(Planes::WORD, Planes::WORD);
            tiles.claim_span(DEPTH_A, (0, 12), both, &[], Planes::NONE);
            // Colour over some of it: a depth-only fill is refused there
            tiles.claim_span(COLOUR_A, (3, 3), write(), &[], Planes::NONE);
            tiles.claim_span(DEPTH_B, (8, 2), both, &[], Planes::NONE);
        };
        for planes in [Planes::WORD, Planes::HIGH24, Planes::LOW8] {
            let mut together = Tiles::new();
            prepare(&mut together);
            let refused = together.fill(0..12, planes, 0xABCD_EF12);
            let mut apart = Tiles::new();
            prepare(&mut apart);
            let one_by_one: Vec<u32> = (0..12)
                .flat_map(|tile| apart.fill([tile], planes, 0xABCD_EF12))
                .collect();
            assert_eq!(refused, one_by_one);
            assert!(together.tiles == apart.tiles);
            let mut spanned = Tiles::new();
            prepare(&mut spanned);
            assert_eq!(spanned.fill_span((0, 12), planes, 0xABCD_EF12), one_by_one);
            assert!(spanned.tiles == apart.tiles);
            for holder in [DEPTH_A, COLOUR_A, DEPTH_B] {
                let changed = |tiles: &Tiles<u32>| {
                    tiles.owners[tiles.slots[&holder] as usize]
                        .as_ref()
                        .unwrap()
                        .changed
                };
                assert_eq!(changed(&together), changed(&apart));
                assert_eq!(changed(&spanned), changed(&apart));
            }
        }
    }

    #[test]
    fn a_holder_keeps_what_it_holds_without_loads() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..3, write());
        assert!(claim(&mut tiles, COLOUR_A, 0..3, write()).is_empty());
        assert!(tiles.holds(COLOUR_A, 0..3, Planes::WORD));
        assert!(!tiles.holds(COLOUR_A, 0..4, Planes::WORD));
    }

    #[test]
    fn another_reading_loads_straight_from_the_image_that_has_the_bits() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..4, write());
        let taken = claim(&mut tiles, COLOUR_B, 2..6, write());
        assert_eq!(
            taken.loads,
            [
                image_load(COLOUR_B, vec![2, 3], Planes::WORD, COLOUR_A),
                fill_load(COLOUR_B, vec![4, 5], Planes::WORD, 0),
            ]
        );
        // Written by the other reading: the first one loads them back when it next needs them
        let back = claim(&mut tiles, COLOUR_A, 0..4, read());
        assert_eq!(
            back.loads,
            [image_load(COLOUR_A, vec![2, 3], Planes::WORD, COLOUR_B)]
        );
    }

    #[test]
    fn a_reader_shares_the_tiles_and_the_writer_keeps_them() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..2, write());
        assert_eq!(claim(&mut tiles, COLOUR_B, 0..2, read()).loads.len(), 1);
        // Both current: neither loads again
        assert!(claim(&mut tiles, COLOUR_A, 0..2, write()).is_empty());
        // Written since: the reader's copy is stale
        assert_eq!(claim(&mut tiles, COLOUR_B, 0..2, read()).loads.len(), 1);
    }

    #[test]
    fn tiles_overwritten_whole_are_not_loaded() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..4, write());
        let taken = tiles.claim(COLOUR_B, 0..4, write(), &[0, 1, 2], Planes::WORD);
        assert_eq!(
            taken.loads,
            [image_load(COLOUR_B, vec![3], Planes::WORD, COLOUR_A)]
        );
        assert!(tiles.holds(COLOUR_B, 0..4, Planes::WORD));
    }

    #[test]
    fn a_fill_writes_no_image_and_the_next_claim_clears_its_own() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..4, write());
        assert!(tiles.fill(0..4, Planes::WORD, 0x1234_5678).is_empty());
        assert_eq!(tiles.filled(1), Some(0x1234_5678));
        // The image that was cleared through another reading clears too
        let again = claim(&mut tiles, COLOUR_A, 0..2, write());
        assert_eq!(
            again.loads,
            [fill_load(COLOUR_A, vec![0, 1], Planes::WORD, 0x1234_5678)]
        );
        let depth = claim(
            &mut tiles,
            DEPTH_A,
            2..4,
            Access::planes(Planes::HIGH24, Planes::HIGH24),
        );
        assert_eq!(
            depth.loads,
            [fill_load(DEPTH_A, vec![2, 3], Planes::HIGH24, 0x1234_5600)]
        );
    }

    #[test]
    fn a_stencil_only_pass_leaves_the_depth_plane_where_it_is() {
        let mut tiles = Tiles::new();
        let both = Access::planes(Planes::WORD, Planes::WORD);
        claim(&mut tiles, DEPTH_A, 0..2, both);
        let stencil = Access::planes(Planes::LOW8, Planes::LOW8);
        let taken = claim(&mut tiles, DEPTH_B, 0..2, stencil);
        assert_eq!(
            taken.loads,
            [image_load(DEPTH_B, vec![0, 1], Planes::LOW8, DEPTH_A)]
        );
        // The first image still has the depth, and takes the stencil back alone
        let back = claim(&mut tiles, DEPTH_A, 0..2, both);
        assert_eq!(
            back.loads,
            [image_load(DEPTH_A, vec![0, 1], Planes::LOW8, DEPTH_B)]
        );
    }

    #[test]
    fn colour_changing_the_low_byte_leaves_the_depth_plane_current() {
        let mut tiles = Tiles::new();
        let both = Access::planes(Planes::WORD, Planes::WORD);
        claim(&mut tiles, DEPTH_A, 0..2, both);
        let taken = claim(
            &mut tiles,
            COLOUR_A,
            0..2,
            Access::word_changing(Planes::LOW8),
        );
        assert_eq!(
            taken.loads,
            [image_load(COLOUR_A, vec![0, 1], Planes::WORD, DEPTH_A)]
        );
        // The depth never goes through a word: only the stencil comes back
        let depth = Access::planes(Planes::HIGH24, Planes::NONE);
        assert!(claim(&mut tiles, DEPTH_A, 0..2, depth).is_empty());
        let back = claim(&mut tiles, DEPTH_A, 0..1, both);
        assert_eq!(
            back.loads,
            [image_load(DEPTH_A, vec![0], Planes::LOW8, COLOUR_A)]
        );
        // Another colour image takes both planes from the one that has the whole word
        let other = claim(&mut tiles, COLOUR_B, 1..2, read());
        assert_eq!(
            other.loads,
            [image_load(COLOUR_B, vec![1], Planes::WORD, COLOUR_A)]
        );
        // Depth written where only colour has the stencil takes the stencil too
        let write_depth = Access::planes(Planes::HIGH24, Planes::HIGH24);
        let taken = claim(&mut tiles, DEPTH_A, 1..2, write_depth);
        assert_eq!(
            taken.loads,
            [image_load(DEPTH_A, vec![1], Planes::LOW8, COLOUR_A)]
        );
    }

    #[test]
    fn colour_reads_depth_and_stencil_of_one_image_as_whole_words() {
        let mut tiles = Tiles::new();
        claim(
            &mut tiles,
            DEPTH_A,
            0..2,
            Access::planes(Planes::WORD, Planes::WORD),
        );
        let taken = claim(&mut tiles, COLOUR_A, 0..2, read());
        assert_eq!(
            taken.loads,
            [image_load(COLOUR_A, vec![0, 1], Planes::WORD, DEPTH_A)]
        );
    }

    #[test]
    fn a_depth_image_writing_one_plane_over_colour_takes_the_other_too() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..1, write());
        let stencil = Access::planes(Planes::LOW8, Planes::LOW8);
        let taken = tiles.claim(DEPTH_A, 0..1, stencil, &[0], Planes::LOW8);
        // The stencil is overwritten whole; the depth plane comes from the colour image
        assert_eq!(
            taken.loads,
            [image_load(DEPTH_A, vec![0], Planes::HIGH24, COLOUR_A)]
        );
        // The colour image then takes whole words from the depth image, never from itself
        let back = claim(&mut tiles, COLOUR_A, 0..1, read());
        assert_eq!(
            back.loads,
            [image_load(COLOUR_A, vec![0], Planes::WORD, DEPTH_A)]
        );
    }

    #[test]
    fn planes_of_two_depth_images_meet_in_one_before_colour_reads_them() {
        let mut tiles = Tiles::new();
        claim(
            &mut tiles,
            DEPTH_A,
            0..1,
            Access::planes(Planes::WORD, Planes::WORD),
        );
        tiles.claim(
            DEPTH_B,
            0..1,
            Access::planes(Planes::HIGH24, Planes::HIGH24),
            &[0],
            Planes::HIGH24,
        );
        let taken = claim(&mut tiles, COLOUR_A, 0..1, read());
        assert_eq!(
            taken.loads,
            [
                image_load(DEPTH_B, vec![0], Planes::LOW8, DEPTH_A),
                image_load(COLOUR_A, vec![0], Planes::WORD, DEPTH_B),
            ]
        );
        assert!(taken.lost.is_empty());
    }

    #[test]
    fn colour_takes_one_plane_from_an_image_and_the_other_from_a_fill() {
        let mut tiles = Tiles::new();
        claim(
            &mut tiles,
            DEPTH_A,
            0..1,
            Access::planes(Planes::WORD, Planes::WORD),
        );
        assert!(tiles.fill(0..1, Planes::LOW8, 0xFFFF_FF7F).is_empty());
        let taken = claim(&mut tiles, COLOUR_A, 0..1, read());
        assert_eq!(
            taken.loads,
            [Load {
                to: COLOUR_A,
                tiles: vec![0],
                planes: Planes::WORD,
                image: Some(DEPTH_A),
                image_planes: Planes::HIGH24,
                fill: 0x7F,
            }]
        );
    }

    #[test]
    fn a_one_plane_fill_over_colour_alone_is_refused() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..2, write());
        assert_eq!(tiles.fill(0..2, Planes::LOW8, 0), [0, 1]);
        assert!(tiles.holds(COLOUR_A, 0..2, Planes::WORD));
    }

    #[test]
    fn tiles_wrap_round_edram() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, TILES - 1..TILES + 1, write());
        assert!(tiles.holds(COLOUR_A, [TILES - 1, 0], Planes::WORD));
    }

    #[test]
    fn a_forgotten_holder_leaves_its_readers_and_reports_what_only_it_had() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, COLOUR_A, 0..4, write());
        claim(&mut tiles, COLOUR_B, 0..2, read());
        assert_eq!(tiles.sole_tiles(COLOUR_A), [2, 3]);
        // Two tiles, two planes each
        assert_eq!(tiles.forget(COLOUR_A), 4);
        assert!(tiles.holds(COLOUR_B, 0..2, Planes::WORD));
        assert_eq!(tiles.filled(2), Some(0));
    }

    #[test]
    fn a_set_past_its_slots_drops_its_oldest_reader() {
        let mut tiles = Tiles::new();
        claim(&mut tiles, 0, 0..1, write());
        for reader in 1..=SET_SLOTS as u32 {
            claim(&mut tiles, reader, 0..1, read());
        }
        assert!(!tiles.holds(0, 0..1, Planes::WORD));
        assert!(tiles.holds(SET_SLOTS as u32, 0..1, Planes::WORD));
    }

    /// A claim stands while its holder's tiles are its own: its own claims and fills of
    /// other tiles leave it, a fill of its tiles or another holder's claim of them ends it
    #[test]
    fn a_claim_stands_until_its_tiles_change_hands() {
        let write = Access::word(true);
        let mut tiles = Tiles::new();
        assert!(!tiles.stands('a', (0, 8), write));
        tiles.claim_span('a', (0, 8), write, &[], Planes::NONE);
        tiles.claim_span('c', (20, 4), write, &[], Planes::NONE);
        tiles.fill_span((8, 4), Planes::WORD, 7);
        assert!(tiles.stands('a', (0, 8), write));
        // Less of it stands too; more does not
        assert!(tiles.stands('a', (2, 4), Access::word(false)));
        assert!(!tiles.stands('a', (0, 9), write));
        // Its own tiles claimed again, tiles of nobody filled, another holder's tiles taken
        tiles.claim('a', 2..6, Access::word(false), &[], Planes::NONE);
        tiles.fill_span((8, 4), Planes::WORD, 9);
        tiles.claim('b', 20..22, write, &[], Planes::NONE);
        assert!(tiles.stands('a', (0, 8), write));
        assert!(!tiles.stands('c', (20, 4), write));
        tiles.fill_span((2, 2), Planes::WORD, 0);
        assert!(!tiles.stands('a', (0, 8), write));
        // Claimed again, it stands again; then another holder reads two of its tiles
        tiles.claim_span('a', (0, 8), write, &[], Planes::NONE);
        assert!(tiles.stands('a', (0, 8), write));
        tiles.claim('b', 6..8, Access::word(false), &[], Planes::NONE);
        assert!(!tiles.stands('a', (0, 8), write));
    }
}
