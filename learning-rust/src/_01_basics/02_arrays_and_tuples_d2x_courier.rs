//! # Arrays and Tuples — D2X Courier Reference
//!
//! This module demonstrates two fixed-size compound data types in Rust:
//!
//! ## Arrays
//! - Store elements of the same type (homogeneous).
//! - Have a fixed length known at compile time.
//! - Use zero-based indexing.
//! - Support safe element access through `.get()`.
//! - Can be iterated over by value or by reference.
//!
//! ## Tuples
//! - Store values of different types (heterogeneous).
//! - Have a fixed number of fields.
//! - Support positional access using `.0`, `.1`, etc.
//! - Support destructuring into individual variables.
//!
//! ## Additional concepts
//! - Mutable arrays and tuples.
//! - Immutable and mutable references.
//! - Array iteration.
//! - Single-element tuples.
//! - Unit type `()`.
//!
//! This example uses a fictional D2X Courier service to make
//! the concepts easier to understand.

/// Number of regional dispatch hubs tracked per daily shift.
const HUB_COUNT: usize = 4;

/// Prints a shipment summary and returns its basic information.
///
/// The returned tuple contains:
/// - Shipment name (`String`)
/// - Shipment weight in grams (`u16`)
/// - Express delivery status (`bool`)
fn get_shipment_info() -> (String, u16, bool) {
    (
        String::from("Rice Sack"),
        5000,
        true,
    )
}

fn main() {
    // =====================================================================
    // 1. ARRAYS — SAME TYPE, FIXED LENGTH
    // =====================================================================

    println!("=== D2X Arrays: Hub Parcel Counts ===");

    // An array stores multiple elements of the same data type.
    //
    // Syntax: [element_type; length]
    //
    // Here:
    // u16  = element type
    // 4    = number of elements
    //
    // The array's length is fixed.
    let hub_parcels: [u16; HUB_COUNT] = [120, 85, 140, 60];

    // Type inference: Rust understands that this is [i32; 3].
    let daily_deliveries = [10, 20, 30];

    // Repeat syntax:
    // [initial_value; number_of_elements]
    //
    // Creates an array containing four zero values.
    let mut delayed_per_hub: [u8; HUB_COUNT] = [0; HUB_COUNT];

    // ---------------------------------------------------------
    // Array indexing
    // ---------------------------------------------------------

    // Arrays use zero-based indexing.
    println!("Mirpur hub (index 0): {}", hub_parcels[0]);
    println!("Total hubs tracked: {}", hub_parcels.len());

    // ---------------------------------------------------------
    // Modifying array elements
    // ---------------------------------------------------------

    // The array must be declared with `mut` to modify its elements.
    delayed_per_hub[1] = 3;
    delayed_per_hub[3] = 1;

    println!("Delayed parcels per hub: {:?}", delayed_per_hub);

    // ---------------------------------------------------------
    // Safe array access with .get()
    // ---------------------------------------------------------

    // Direct indexing can panic if the index is invalid.
    //
    // .get(index) returns:
    // Some(&value) -> element exists
    // None         -> index is out of bounds

    println!("Safe lookup at index 2: {:?}", hub_parcels.get(2));
    println!("Safe lookup at index 10: {:?}", hub_parcels.get(10));

    // Handling Option with match.
    match hub_parcels.get(10) {
        Some(count) => println!("Parcel count: {}", count),
        None => println!("Invalid hub index!"),
    }

    // ---------------------------------------------------------
    // Array iteration by value
    // ---------------------------------------------------------

    // For this Copy array, iterating by value does not prevent
    // later use of the original array.
    let mut total_parcels: u32 = 0;

    for count in hub_parcels {
        total_parcels += u32::from(count);
    }

    println!("Total parcels across hubs: {}", total_parcels);

    // ---------------------------------------------------------
    // Array iteration by reference
    // ---------------------------------------------------------

    // &hub_parcels creates an immutable reference.
    // The array is borrowed, not moved.
    //
    // `count` is &u16, so *count accesses its actual value.
    let mut reference_total: u32 = 0;

    for count in &hub_parcels {
        reference_total += u32::from(*count);
    }

    println!("Total using references: {}", reference_total);

    // ---------------------------------------------------------
    // Using .iter()
    // ---------------------------------------------------------

    // .iter() provides an iterator over immutable references.
    for (index, count) in hub_parcels.iter().enumerate() {
        println!("Hub {}: {} parcels", index, count);
    }

    // ---------------------------------------------------------
    // Using .iter_mut()
    // ---------------------------------------------------------

    // .iter_mut() provides mutable references to array elements.
    // This allows us to modify each element without indexing.
    let mut adjusted_deliveries = daily_deliveries;

    for delivery in adjusted_deliveries.iter_mut() {
        *delivery += 5;
    }

    println!("Adjusted deliveries: {:?}", adjusted_deliveries);

    // =====================================================================
    // 2. TUPLES — DIFFERENT TYPES, FIXED LENGTH
    // =====================================================================

    println!("\n=== D2X Tuples: Shipment Records ===");

    // A tuple groups values of different types into one value.
    //
    // Tuple structure:
    // (&str, u16, f64, bool)
    //
    // Fields:
    // .0 -> shipment name
    // .1 -> weight in grams
    // .2 -> shipping fee in BDT
    // .3 -> express delivery status

    let shipment: (&str, u16, f64, bool) =
        ("Aata Sack - 5kg", 5000, 180.0, true);

    // ---------------------------------------------------------
    // Accessing tuple fields
    // ---------------------------------------------------------

    println!("Shipment item: {}", shipment.0);
    println!("Shipment weight: {}g", shipment.1);
    println!("Shipment fee: BDT {:.2}", shipment.2);
    println!("Express delivery: {}", shipment.3);

    // ---------------------------------------------------------
    // Tuple destructuring
    // ---------------------------------------------------------

    // Destructuring extracts tuple values into separate variables.
    let (item_name, weight_grams, fee_bdt, is_express) = shipment;

    println!(
        "Destructured -> Item: {}, Weight: {}g, Fee: {:.2}, Express: {}",
        item_name,
        weight_grams,
        fee_bdt,
        is_express
    );

    // ---------------------------------------------------------
    // Partial destructuring
    // ---------------------------------------------------------

    // `..` ignores the remaining tuple fields.
    let (only_label, ..) = shipment;

    println!("Shipment label: {}", only_label);

    // =====================================================================
    // 3. MUTABLE TUPLES
    // =====================================================================

    println!("\n=== Mutable Tuples ===");

    // A mutable tuple allows its fields to be modified.
    let mut rider_status: (&str, u8, bool) = ("Rahim", 4, false);

    // Update the second field: deliveries completed.
    rider_status.1 += 1;

    // Update the third field: rider is on break.
    rider_status.2 = true;

    println!("Updated rider status: {:?}", rider_status);

    // =====================================================================
    // 4. SINGLE-ELEMENT TUPLE
    // =====================================================================

    println!("\n=== Single-Element Tuples ===");

    // A trailing comma is required for a single-element tuple.
    let single_code: (u16,) = (1001,);

    // Without a comma, this is just a regular integer.
    let normal_code = (1001);

    println!("Single-element tuple: {:?}", single_code);
    println!("Regular integer: {}", normal_code);

    // =====================================================================
    // 5. NESTED TUPLES
    // =====================================================================

    println!("\n=== Nested Tuples ===");

    // A tuple can contain another tuple.
    let courier_location: ((i32, i32), &str) = ((23, 90), "Mirpur");

    println!("Latitude: {}", courier_location.0.0);
    println!("Longitude: {}", courier_location.0.1);
    println!("Area: {}", courier_location.1);

    // =====================================================================
    // 6. TUPLE RETURN VALUES
    // =====================================================================

    println!("\n=== Function Returning a Tuple ===");

    let (name, weight, express) = get_shipment_info();

    println!("Shipment: {}", name);
    println!("Weight: {}g", weight);
    println!("Express: {}", express);

    // =====================================================================
    // 7. UNIT TYPE ()
    // =====================================================================

    println!("\n=== Unit Type ===");

    // The empty tuple is called the unit type.
    // It represents the absence of a meaningful value.
    let nothing: () = ();

    println!("Unit value: {:?}", nothing);

    // Functions without an explicit return value return ().
    let result: () = print_courier_message();

    println!("Function result: {:?}", result);

    println!("\n=== D2X Courier Array and Tuple Examples Completed ===");
}

/// Prints a simple courier service message.
///
/// This function does not return a meaningful value.
/// Its return type is implicitly `()`.
fn print_courier_message() {
    println!("D2X Courier is operational!");
}