// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! XDBF: the title resource database inside an executable (title name, icon, achievements).
//! The library needs the title name (string 0x8000) and the title image (image 0x8000), a
//! running title its achievements.

pub mod constants;

use self::constants::*;
use crate::bytes::Bytes;
use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug)]
struct EntryRef {
    namespace: u16,
    id: u64,
    offset: u32,
    size: u32,
}

/// An achievement a title defines, its texts in one language
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Achievement {
    pub id: u32,
    pub label: String,
    pub description: String,
    /// Shown in place of the description until it is earned
    pub unachieved: String,
    pub image_id: u32,
    pub gamerscore: u32,
    pub flags: u32,
}

pub struct Xdbf<'a> {
    data: Bytes<'a>,
    data_start: usize,
    entries: Vec<EntryRef>,
}

impl<'a> Xdbf<'a> {
    pub fn parse(raw: &'a [u8]) -> Result<Self> {
        let bytes = Bytes::new(raw);
        if bytes.slice(0, 4)? != MAGIC {
            return Err(Error::malformed("not an XDBF database"));
        }
        let table_length = bytes.u32_be(ENTRY_TABLE_LENGTH)?;
        let count = bytes.u32_be(ENTRY_COUNT)?;
        let free_length = bytes.u32_be(FREE_TABLE_LENGTH)?;
        if table_length > MAX_ENTRIES || count > table_length || free_length > MAX_ENTRIES {
            return Err(Error::malformed("XDBF table sizes out of range"));
        }
        let entries = (0..count as usize)
            .map(|index| {
                let entry = bytes.sub(HEADER_SIZE + index * ENTRY_SIZE, ENTRY_SIZE)?;
                Ok(EntryRef {
                    namespace: entry.u16_be(ENTRY_NAMESPACE)?,
                    id: entry.u64_be(ENTRY_ID)?,
                    offset: entry.u32_be(ENTRY_OFFSET)?,
                    size: entry.u32_be(ENTRY_LENGTH)?,
                })
            })
            .collect::<Result<_>>()?;
        let data_start = HEADER_SIZE
            + table_length as usize * ENTRY_SIZE
            + free_length as usize * FREE_ENTRY_SIZE;
        Ok(Self {
            data: bytes,
            data_start,
            entries,
        })
    }

    pub fn entry(&self, namespace: u16, id: u64) -> Result<Option<&'a [u8]>> {
        let Some(entry) = self
            .entries
            .iter()
            .find(|entry| entry.namespace == namespace && entry.id == id)
        else {
            return Ok(None);
        };
        self.data
            .slice(self.data_start + entry.offset as usize, entry.size as usize)
            .map(Some)
    }

    /// The title image (PNG), if present.
    pub fn title_image(&self) -> Result<Option<&'a [u8]>> {
        self.entry(NAMESPACE_IMAGE, TITLE_ID_ENTRY)
    }

    pub fn default_language(&self) -> Result<Option<u64>> {
        let Some(xstc) = self.entry(NAMESPACE_METADATA, XSTC_ID)? else {
            return Ok(None);
        };
        let xstc = Bytes::new(xstc);
        if xstc.slice(0, 4)? != XSTC_MAGIC {
            return Err(Error::malformed("XSTC entry without its magic"));
        }
        Ok(Some(xstc.u32_be(XSTC_DEFAULT_LANGUAGE)? as u64))
    }

    /// String `id` of the string table for `language`.
    pub fn string(&self, language: u64, id: u16) -> Result<Option<String>> {
        let Some(table) = self.entry(NAMESPACE_STRING_TABLE, language)? else {
            return Ok(None);
        };
        let table = Bytes::new(table);
        if table.slice(0, 4)? != XSTR_MAGIC {
            return Err(Error::malformed("string table without its magic"));
        }
        let count = table.u16_be(XSTR_COUNT)?;
        let mut at = XSTR_ENTRIES;
        for _ in 0..count {
            let string_id = table.u16_be(at)?;
            let length = table.u16_be(at + 2)? as usize;
            if string_id == id {
                return Ok(Some(
                    String::from_utf8_lossy(table.slice(at + 4, length)?).into_owned(),
                ));
            }
            at += 4 + length;
        }
        Ok(None)
    }

    /// String `id` in `language`, else in the default language, else in English
    fn text(&self, language: u64, id: u16) -> Result<String> {
        let default = self.default_language()?.unwrap_or(LANGUAGE_ENGLISH);
        for language in [language, default, LANGUAGE_ENGLISH] {
            if let Some(text) = self.string(language, id)? {
                return Ok(text);
            }
        }
        Ok(String::new())
    }

    /// The achievements the title defines (none without the entry), texts in `language`
    pub fn achievements(&self, language: u32) -> Result<Vec<Achievement>> {
        let Some(entry) = self.entry(NAMESPACE_METADATA, XACH_ID)? else {
            return Ok(Vec::new());
        };
        let entry = Bytes::new(entry);
        if entry.slice(0, 4)? != XACH_MAGIC {
            return Err(Error::malformed("XACH entry without its magic"));
        }
        let language = u64::from(language);
        (0..entry.u16_be(XACH_COUNT)? as usize)
            .map(|index| {
                let record = entry.sub(XACH_ENTRIES + index * XACH_ENTRY_SIZE, XACH_ENTRY_SIZE)?;
                Ok(Achievement {
                    id: record.u16_be(0)?.into(),
                    label: self.text(language, record.u16_be(XACH_LABEL)?)?,
                    description: self.text(language, record.u16_be(XACH_DESCRIPTION)?)?,
                    unachieved: self.text(language, record.u16_be(XACH_UNACHIEVED)?)?,
                    image_id: record.u32_be(XACH_IMAGE)?,
                    gamerscore: record.u16_be(XACH_GAMERSCORE)?.into(),
                    flags: record.u32_be(XACH_FLAGS)?,
                })
            })
            .collect()
    }

    /// The languages the title has string tables for (their ids, XC_LANGUAGE numbering), in
    /// id order: the languages its dashboard texts (name, achievements) come in
    pub fn languages(&self) -> Vec<u32> {
        let mut languages: Vec<u32> = self
            .entries
            .iter()
            .filter(|entry| entry.namespace == NAMESPACE_STRING_TABLE)
            .filter_map(|entry| u32::try_from(entry.id).ok())
            .collect();
        languages.sort_unstable();
        languages.dedup();
        languages
    }

    /// The title name in `language`, if its table has one
    pub fn title_name_in(&self, language: u32) -> Result<Option<String>> {
        self.string(language as u64, TITLE_ID_ENTRY as u16)
    }

    /// The title name in the default language, else English.
    pub fn title_name(&self) -> Result<Option<String>> {
        let id = TITLE_ID_ENTRY as u16;
        if let Some(language) = self.default_language()? {
            if let Some(name) = self.string(language, id)? {
                return Ok(Some(name));
            }
        }
        self.string(LANGUAGE_ENGLISH, id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A database with an English string table and an image.
    fn database() -> Vec<u8> {
        let mut strings = XSTR_MAGIC.to_vec();
        strings.extend_from_slice(&[0; 8]);
        strings.extend_from_slice(&1u16.to_be_bytes());
        strings.extend_from_slice(&0x8000u16.to_be_bytes());
        strings.extend_from_slice(&3u16.to_be_bytes());
        strings.extend_from_slice(b"NFS");
        let image = b"\x89PNG".to_vec();
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        for (namespace, id, offset, size) in [
            (
                NAMESPACE_STRING_TABLE,
                LANGUAGE_ENGLISH,
                0u32,
                strings.len(),
            ),
            (
                NAMESPACE_IMAGE,
                TITLE_ID_ENTRY,
                strings.len() as u32,
                image.len(),
            ),
        ] {
            out.extend_from_slice(&namespace.to_be_bytes());
            out.extend_from_slice(&id.to_be_bytes());
            out.extend_from_slice(&offset.to_be_bytes());
            out.extend_from_slice(&(size as u32).to_be_bytes());
        }
        out.extend(strings);
        out.extend(image);
        out
    }

    #[test]
    fn reads_title_name_and_image() {
        let raw = database();
        let xdbf = Xdbf::parse(&raw).unwrap();
        assert_eq!(xdbf.title_name().unwrap().as_deref(), Some("NFS"));
        assert_eq!(xdbf.title_image().unwrap(), Some(&b"\x89PNG"[..]));
    }

    #[test]
    fn rejects_inconsistent_tables() {
        let mut raw = database();
        raw[ENTRY_COUNT..ENTRY_COUNT + 4].copy_from_slice(&5u32.to_be_bytes());
        assert!(Xdbf::parse(&raw).is_err());
    }

    /// A database of entries, as `database` lays them out
    fn pack(entries: &[(u16, u64, Vec<u8>)]) -> Vec<u8> {
        let count = entries.len() as u32;
        let mut out = MAGIC.to_vec();
        for word in [0, count, count, 0, 0] {
            out.extend_from_slice(&u32::to_be_bytes(word));
        }
        let mut offset = 0;
        for (namespace, id, data) in entries {
            out.extend_from_slice(&namespace.to_be_bytes());
            out.extend_from_slice(&id.to_be_bytes());
            out.extend_from_slice(&u32::to_be_bytes(offset));
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += data.len() as u32;
        }
        for (_, _, data) in entries {
            out.extend_from_slice(data);
        }
        out
    }

    fn strings(texts: &[(u16, &str)]) -> Vec<u8> {
        let mut out = XSTR_MAGIC.to_vec();
        out.extend_from_slice(&[0; 8]);
        out.extend_from_slice(&(texts.len() as u16).to_be_bytes());
        for (id, text) in texts {
            out.extend_from_slice(&id.to_be_bytes());
            out.extend_from_slice(&(text.len() as u16).to_be_bytes());
            out.extend_from_slice(text.as_bytes());
        }
        out
    }

    #[test]
    fn achievements_come_in_the_language_asked_for_or_in_english() {
        const GERMAN: u64 = 3;
        let mut list = XACH_MAGIC.to_vec();
        list.extend_from_slice(&[0; 8]);
        list.extend_from_slice(&1u16.to_be_bytes());
        for half in [59u16, 1, 2, 3] {
            list.extend_from_slice(&half.to_be_bytes());
        }
        list.extend_from_slice(&7u32.to_be_bytes());
        list.extend_from_slice(&5u16.to_be_bytes());
        list.extend_from_slice(&0u16.to_be_bytes());
        list.extend_from_slice(&0x0Cu32.to_be_bytes());
        list.extend_from_slice(&[0; 16]);
        let raw = pack(&[
            (NAMESPACE_METADATA, XACH_ID, list),
            (
                NAMESPACE_STRING_TABLE,
                LANGUAGE_ENGLISH,
                strings(&[(1, "First"), (2, "Done"), (3, "Do it")]),
            ),
            (NAMESPACE_STRING_TABLE, GERMAN, strings(&[(1, "Erster")])),
        ]);
        let found = Xdbf::parse(&raw).unwrap().achievements(3).unwrap();
        assert_eq!(
            found,
            [Achievement {
                id: 59,
                label: "Erster".into(),
                description: "Done".into(),
                unachieved: "Do it".into(),
                image_id: 7,
                gamerscore: 5,
                flags: 0x0C,
            }]
        );
        assert!(Xdbf::parse(&database())
            .unwrap()
            .achievements(1)
            .unwrap()
            .is_empty());
    }
}
