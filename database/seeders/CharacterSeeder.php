<?php

namespace Database\Seeders;

use App\Models\Actor;
use App\Models\Character;
use App\Models\Movie;
use Illuminate\Database\Seeder;

class CharacterSeeder extends Seeder
{
    /**
     * Menghubungkan seluruh aktor terdaftar dengan filmografi dan nama peran karakter masing-masing di tabel characters MySQL.
     */
    public function run(): void
    {
        $mapping = [
            // Bayu Eko Moektito
            ['actor' => 'Bayu Eko Moektito', 'movie' => 'Yowis Ben',               'year' => 2018, 'role' => 'Bayu'],
            ['actor' => 'Bayu Eko Moektito', 'movie' => 'Yowis Ben 2',             'year' => 2019, 'role' => 'Bayu'],
            ['actor' => 'Bayu Eko Moektito', 'movie' => 'Sekawan Limo',            'year' => 2024, 'role' => 'Bagas'],

            // Brandon Salim
            ['actor' => 'Brandon Salim',     'movie' => 'Winter in Tokyo',         'year' => 2016, 'role' => 'Tomoyuki'],
            ['actor' => 'Brandon Salim',     'movie' => 'The Underdogs',           'year' => 2017, 'role' => 'Dio'],
            ['actor' => 'Brandon Salim',     'movie' => 'Yowis Ben',               'year' => 2018, 'role' => 'Nando'],

            // Iko Uwais
            ['actor' => 'Iko Uwais',         'movie' => 'Merantau',                'year' => 2009, 'role' => 'Yuda'],
            ['actor' => 'Iko Uwais',         'movie' => 'The Raid',                'year' => 2011, 'role' => 'Rama'],
            ['actor' => 'Iko Uwais',         'movie' => 'Headshot',                'year' => 2016, 'role' => 'Ishmael / Abdi'],
            ['actor' => 'Iko Uwais',         'movie' => 'The Night Comes for Us',  'year' => 2018, 'role' => 'Arian'],

            // Joshua Suherman
            ['actor' => 'Joshua Suherman',   'movie' => 'Joshua Oh Joshua',        'year' => 2000, 'role' => 'Joshua / Jojo'],
            ['actor' => 'Joshua Suherman',   'movie' => 'Tendangan dari Langit',   'year' => 2011, 'role' => 'Purnomo'],
            ['actor' => 'Joshua Suherman',   'movie' => 'Yowis Ben',               'year' => 2018, 'role' => 'Doni'],
            ['actor' => 'Joshua Suherman',   'movie' => 'Ganjil Genap',            'year' => 2023, 'role' => 'Nandi'],

            // Reza Rahadian
            ['actor' => 'Reza Rahadian',     'movie' => 'Habibie & Ainun',         'year' => 2012, 'role' => 'B. J. Habibie'],
            ['actor' => 'Reza Rahadian',     'movie' => 'My Stupid Boss',          'year' => 2016, 'role' => 'Bossman'],
            ['actor' => 'Reza Rahadian',     'movie' => 'Layangan Putus the Movie','year' => 2023, 'role' => 'Aris'],

            // Tutus Thomson
            ['actor' => 'Tutus Thomson',     'movie' => 'Yowis Ben',               'year' => 2018, 'role' => 'Yayan'],
            ['actor' => 'Tutus Thomson',     'movie' => 'Yowis Ben 2',             'year' => 2019, 'role' => 'Yayan'],
            ['actor' => 'Tutus Thomson',     'movie' => 'Yowis Ben Finale',        'year' => 2021, 'role' => 'Yayan'],

            // Yudha Keling
            ['actor' => 'Yudha Keling',      'movie' => 'Koala Kumal',             'year' => 2016, 'role' => 'Teman Dika'],
            ['actor' => 'Yudha Keling',      'movie' => 'Cek Toko Sebelah',        'year' => 2016, 'role' => 'Pelanggan Toko'],
            ['actor' => 'Yudha Keling',      'movie' => 'After Met You',           'year' => 2019, 'role' => 'Herdi'],
        ];

        foreach ($mapping as $item) {
            $actor = Actor::where('full_name', $item['actor'])->first();
            $movie = Movie::where('title', $item['movie'])
                ->where('release_year', $item['year'])
                ->first();

            if ($actor && $movie) {
                Character::firstOrCreate(
                    ['actor_id' => $actor->id, 'movie_id' => $movie->id],
                    ['character_name' => $item['role']]
                );
            }
        }
    }
}
