// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-tensor contributors

//! Type interfaces for the memref dialect.

use std::{
    cell::Ref,
    fmt::Display,
    ops::{Deref, DerefMut},
};

use pliron::{
    attribute::Attribute,
    builtin::attr_interfaces::TypedAttrInterface,
    builtin::{type_interfaces::FloatTypeInterface, types::IntegerType},
    combine::{self, Parser},
    context::Context,
    derive::{format, type_interface},
    impl_printable_for_display,
    parsable::{Parsable, StateStream},
    result::Result,
    r#type::{Type, TypeHandle, TypeInterfaceHandle, Typed, type_cast, type_impls},
    value::Value,
    verify_err_noloc,
};

/// Each dimension in a shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dimension {
    Dynamic,
    Static(usize),
}

impl Dimension {
    /// Is this dimension compatible with `other`?
    /// - Two static dimensions with unequal sizes are incompatible.
    /// - They are comptabile in all other cases.
    pub fn is_compatible(&self, other: &Dimension) -> bool {
        match (self, other) {
            (Dimension::Static(a), Dimension::Static(b)) => a == b,
            _ => true,
        }
    }

    /// Compute the more precise (static, when known) of two dimensions.
    ///
    /// Returns `None` if the two dimensions are [incompatible](Self::is_compatible).
    pub fn merge(&self, other: &Dimension) -> Option<Dimension> {
        match (self, other) {
            (Dimension::Static(a), Dimension::Static(b)) if a != b => None,
            (Dimension::Dynamic, dim) | (dim, _) => Some(dim.clone()),
        }
    }
}

impl Display for Dimension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Dimension::Dynamic => write!(f, "?"),
            Dimension::Static(size) => write!(f, "{}", size),
        }
    }
}

impl_printable_for_display!(Dimension);

impl Parsable for Dimension {
    type Arg = ();
    type Parsed = Self;
    fn parse<'a>(
        state_stream: &mut pliron::parsable::StateStream<'a>,
        _arg: Self::Arg,
    ) -> pliron::parsable::ParseResult<'a, Self::Parsed> {
        combine::parser::char::char('?')
            .map(|_| Dimension::Dynamic)
            .or(usize::parser(()).map(Dimension::Static))
            .parse_stream(state_stream)
            .into_result()
    }
}

/// The size of each dimension of a multi-dimensional [ShapedType].
#[format("vec($0, Char(`x`))")]
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Shape(Vec<Dimension>);

impl Shape {
    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Are all dimensions static?
    pub fn is_static(&self) -> bool {
        self.iter().all(|dim| matches!(dim, Dimension::Static(_)))
    }

    /// Number of dynamic dimensions.
    pub fn num_dynamic_dimensions(&self) -> usize {
        self.iter()
            .filter(|dim| matches!(dim, Dimension::Dynamic))
            .count()
    }

    /// Number of elements: the product of the sizes of all dimensions.
    ///
    /// Returns `None` if any dimension is dynamic.
    pub fn num_elements(&self) -> Option<usize> {
        self.iter()
            .map(|dim| match dim {
                Dimension::Static(size) => Some(*size),
                Dimension::Dynamic => None,
            })
            .product()
    }

    /// Is this shape compatible with `other`?
    ///
    /// Two shapes are compatible if
    /// - their ranks are equal, and
    /// - their dimensions are pairwise [compatible](Dimension::is_compatible).
    pub fn is_compatible(&self, other: &Shape) -> bool {
        self.rank() == other.rank() && self.iter().zip(other).all(|(a, b)| a.is_compatible(b))
    }

    /// Merge two shapes by [merging](Dimension::merge) their dimensions.
    ///
    /// Returns `None` if the two shapes are [incompatible](Self::is_compatible).
    pub fn merge(&self, other: &Shape) -> Option<Shape> {
        if self.rank() != other.rank() {
            return None;
        }
        self.iter().zip(other).map(|(a, b)| a.merge(b)).collect()
    }
}

impl Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, dim) in self.iter().enumerate() {
            if i > 0 {
                write!(f, "x")?;
            }
            write!(f, "{dim}")?;
        }
        Ok(())
    }
}

impl Deref for Shape {
    type Target = [Dimension];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Shape {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<Vec<Dimension>> for Shape {
    fn from(dimensions: Vec<Dimension>) -> Self {
        Self(dimensions)
    }
}

impl FromIterator<Dimension> for Shape {
    fn from_iter<I: IntoIterator<Item = Dimension>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a Shape {
    type Item = &'a Dimension;
    type IntoIter = std::slice::Iter<'a, Dimension>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MultiDimensionalTypeErr {
    #[error("Invalid element type {0} for multi-dimensional type")]
    InvalidElementType(String),
}

/// Represents multi-dimensional data, all of whose
/// elements are of the [same type](Self::element_type).
#[type_interface]
pub trait MultiDimensionalType {
    /// Get the element type of the multi-dimensional type.
    fn element_type(&self) -> TypeHandle;

    /// Verify the invariants of the multi-dimensional type.
    fn verify(ty: &dyn Type, ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        let ty = type_cast::<dyn MultiDimensionalType>(ty)
            .expect("We cannot be here if the type does not implement MultiDimensionalType");
        let el_ty = &*ty.element_type().deref(ctx);
        // TODO: Expand later as necessary.
        if !(el_ty.is::<IntegerType>() || type_impls::<dyn FloatTypeInterface>(el_ty)) {
            let ty_str = format!("{}", el_ty.disp(ctx));
            return verify_err_noloc!(MultiDimensionalTypeErr::InvalidElementType(ty_str));
        }
        Ok(())
    }
}

/// A [Shape]d (ranked) [MultiDimensionalType].
#[type_interface]
pub trait ShapedType: MultiDimensionalType {
    /// Get the shape of the shaped type.
    fn shape(&self) -> &Shape;

    /// Are all dimensions static?
    fn has_static_shape(&self) -> bool {
        self.shape().is_static()
    }

    /// Number of dynamic dimensions.
    fn num_dynamic_dimensions(&self) -> usize {
        self.shape().num_dynamic_dimensions()
    }

    /// Number of dimensions (Rank).
    fn rank(&self) -> usize {
        self.shape().rank()
    }

    /// Number of elements: the product of the sizes of all dimensions.
    ///
    /// Returns `None` if any dimension is dynamic.
    fn num_elements(&self) -> Option<usize> {
        self.shape().num_elements()
    }

    /// Verify the invariants of the shaped type.
    fn verify(_ty: &dyn Type, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// Unwrap `value`'s [ShapedType].
pub(crate) fn expect_shaped_type(ctx: &Context, value: Value) -> Ref<'_, dyn ShapedType> {
    Ref::map(value.get_type(ctx).deref(ctx), |ty| {
        type_cast::<dyn ShapedType>(ty).expect("expected a shaped type")
    })
}

/// The type of an element in a [DenseElementsAttr](crate::memref::attributes::DenseElementsAttr).
#[type_interface]
pub trait DenseElementType {
    /// Get the number of bytes that one element uses in the raw buffer:
    /// `ceildiv(bitwidth, 8)`.
    fn element_size(&self) -> usize;

    /// Decode one element and get the builtin scalar attribute for it.
    fn element_attr(&self, ctx: &Context, bytes: &[u8]) -> Box<dyn TypedAttrInterface>;

    /// Get the raw bytes of the scalar `attr`, or `None` if it is not a scalar of this type.
    fn element_bytes(&self, attr: &dyn Attribute) -> Option<Vec<u8>>;

    /// Write one element as a literal.
    fn print_element(&self, bytes: &[u8], f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result;

    /// Get a parser for one element literal. The parser output is the raw bytes.
    fn element_parser<'a>(
        &self,
    ) -> Box<dyn Parser<StateStream<'a>, Output = Vec<u8>, PartialState = ()> + 'a>;

    fn verify(_ty: &dyn Type, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// Alias for a handle around [DenseElementType].
pub type DenseElementTypeHandle = TypeInterfaceHandle<dyn DenseElementType>;

#[cfg(test)]
mod tests {
    use super::{
        Dimension::{Dynamic, Static},
        Shape,
    };

    #[test]
    fn shape_merge_rules() {
        let shape = |dims: &[_]| Shape::from(dims.to_vec());
        let merge = |a: &[_], b: &[_]| shape(a).merge(&shape(b));
        assert_eq!(merge(&[], &[]), Some(shape(&[])));
        assert_eq!(
            merge(
                &[Static(2), Dynamic, Dynamic],
                &[Dynamic, Static(3), Dynamic]
            ),
            Some(shape(&[Static(2), Static(3), Dynamic]))
        );
        assert_eq!(merge(&[Static(2)], &[Static(3)]), None);
        assert_eq!(merge(&[Static(2)], &[Static(2), Static(3)]), None);
    }
}
