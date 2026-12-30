//! # D2X Courier Basics — Rust Reference Program
//!
//! A beginner reference program modeling a courier service (`D2X LTD.`)
//! to demonstrate core Rust fundamentals:
//! - Constants (`const`) vs. variables (`let`)
//! - Immutability vs. mutability (`mut`)
//! - Shadowing and type casting (`as`)
//! - Integer overflow handling (`checked_add`, `saturating_add`, `wrapping_add`)
//! - Tuples (mixed types) and fixed-size arrays (same type, fixed length)

/// Global constant shared across the program.
/// Constants must have an explicit type and are evaluated at compile time.
const COMPANY_NAME: &str = "D2X LTD.";

/// Maximum weight in kilograms supported by a standard `u8` counter (0..=255).
const MAX_U8_WEIGHT_KG: u8 = 255;

fn main() {
    // =========================================================================
    // 1. VARIABLES & CONSTANTS
    // =========================================================================
    // By default in Rust, variables declared with `let` are immutable (read-only).
    // Rust also infers types automatically when not explicitly annotated.
    println!("Welcome to variables for {}\n===============================", COMPANY_NAME);

    let parcel_name1 = "Aata";        // Inferred as `&str` (string slice)
    let size1: u8 = 6;               // Size in inches (`u8` holds 0 to 255)
    let weight1: u8 = 40;            // Weight in KG (`u8` holds 0 to 255)
    let shipping1: bool = true;      // Boolean flag indicating active shipping

    // `price1` is calculated from `weight1` and `size1` as a `u8`.
    // Watch out: `u8` max is 255! `40 * 6 = 240` fits, but larger weights/sizes can overflow.
    let price1: u8 = weight1 * size1;

    println!("Parcel Name: {}", parcel_name1);
    println!("Size: {} inches", size1);
    println!("Weight: {} kg", weight1);
    println!("Price: {}", price1);
    println!("Shipping active: {}", shipping1);

    // =========================================================================
    // 2. MUTABILITY (`mut`)
    // =========================================================================
    // Without `mut`, reassigning `parcel_name2` causes a compile-time error.
    // Adding `mut` allows changing the value in place (keeping the same type).
    println!("\n\nWelcome to mutables for {}\n===============================", COMPANY_NAME);

    // let parcel_name2 = "Aata";
    // parcel_name2 = "Moyda"; // Error: cannot assign twice to immutable variable

    let mut parcel_name2 = "Aata";
    println!("Before changes: {}", parcel_name2);

    parcel_name2 = "Moyda";
    println!("After changes: {}", parcel_name2);

    // You can also mutate numeric fields like parcel count
    let mut active_parcels: u8 = 3;
    active_parcels += 2;
    println!("Updated active parcels: {}", active_parcels);

    // =========================================================================
    // 3. SHADOWING & TYPE CONVERSION (`as`)
    // =========================================================================
    // Shadowing declares a NEW variable with the same name using `let`.
    // Unlike `mut`, shadowing lets you change the value AND even change the type.
    println!("\n\nWelcome to shadowing for {}\n===============================", COMPANY_NAME);

    let rate_code = "15";                 // Starts as `&str`
    let rate_code: u16 = rate_code.trim().parse().unwrap_or(0); // Shadowed as `u16`

    let base_fee: u8 = 50;
    // Converting `base_fee` (`u8`) to `u16` with `as` so it matches `rate_code` (`u16`)
    let total_charge: u16 = u16::from(base_fee) + rate_code;

    // Shadowing `total_charge` again to format a human-readable summary string
    let total_charge = format!("BDT {total_charge}");
    println!("Shadowed total charge: {}", total_charge);

    // =========================================================================
    // 4. INTEGER OVERFLOW HANDLING
    // =========================================================================
    // A `u8` can only store values from 0 to 255.
    // Adding 1 to 255 overflows: debug builds panic, while release builds wrap.
    println!("\n\nWelcome to overflow for {}\n===============================", COMPANY_NAME);

    let quantity1: u8 = MAX_U8_WEIGHT_KG; // 255
    println!("Initial quantity1: {}", quantity1);

    // `checked_add` returns `None` on overflow instead of panicking
    let checked = quantity1.checked_add(1);

    // `saturating_add` clamps at the max/min bound (`255` for `u8`)
    let saturating = quantity1.saturating_add(1);

    // `wrapping_add` wraps around modulo 256 (`255 + 1` -> `0`)
    let wrapping = quantity1.wrapping_add(1);

    // `{:?}` uses the Debug formatter because `checked` is `Option<u8>` (`Some(val)` or `None`)
    println!("checked_add(1): {:?} | saturating_add(1): {} | wrapping_add(1): {}", checked, saturating, wrapping);

    // =========================================================================
    // 5. TUPLES & ARRAYS (BONUS REFERENCE)
    // =========================================================================
    // Tuple: fixed length, can combine DIFFERENT types.
    // Example: (parcel_label, weight_kg, express_delivery)
    let shipment_summary: (&str, u8, bool) = ("Aata Sack", 25, true);
    let (label, kg, express) = shipment_summary; // Destructuring tuple fields
    println!(
        "\nTuple summary -> item: {}, weight: {}kg, express: {}, first field via .0: {}",
        label, kg, express, shipment_summary.0
    );

    // Array: fixed length, ALL elements must share the SAME type.
    // Example: daily parcel counts for 3 days, and 4 hub slots initialized to 0.
    let daily_parcels: [u16; 3] = [120, 145, 98];
    let hub_queues = [0_u8; 4]; // [0_u8; 4] means four `u8` zeros

    println!("Day 1 parcels: {}", daily_parcels[0]);
    println!("Safe lookup index 5 on daily_parcels: {:?}", daily_parcels.get(5));
    println!("Hub queues length: {}", hub_queues.len());
    
}

