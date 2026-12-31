
use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, Data, DeriveInput, Fields};

#[proc_macro_derive(Component)]
pub fn derive_component(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = input.ident;

    let expanded = quote! {
        impl ::bnan_foundation::ecs::Component for #name {}
    };

    TokenStream::from(expanded)
}

#[proc_macro_derive(Randomizable)]
pub fn standard_gen_derive(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = input.ident;

    // Generate the implementation based on the data type
    let gen_body = match input.data {
        Data::Struct(data) => {
            match data.fields {
                Fields::Named(fields) => {
                    let field_names = fields.named.iter().map(|f| &f.ident);
                    quote! {
                        Self {
                            #( #field_names: ::bnan_foundation::rand::Randomizable::random(rng) ),*
                        }
                    }
                }
                Fields::Unnamed(fields) => {
                    let field_gens = fields.unnamed.iter().map(|_| quote!(::bnan_foundation::rand::Randomizable::random(rng)));
                    quote! {
                        Self( #( #field_gens ),* )
                    }
                }
                Fields::Unit => quote!(Self),
            }
        },
        _ => panic!("Rand derive only supports structs (for now)"),
    };

    // Expand the code
    let expanded = quote! {
        impl ::bnan_foundation::rand::Randomizable for #name {
            fn random(rng: &mut ::bnan_foundation::rand::Rand) -> Self {
                #gen_body
            }
        }
    };

    TokenStream::from(expanded)
}
