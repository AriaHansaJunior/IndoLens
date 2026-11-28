<?php

namespace Database\Seeders;

use App\Models\Movie;
use Illuminate\Database\Seeder;

class MovieSeeder extends Seeder
{
    /**
     * Menyimpan daftar filmografi nyata untuk seluruh aktor terdaftar IndoLens ke tabel movies MySQL.
     */
    public function run(): void
    {
        $movies = [
            // Seri Yowis Ben & Bayu Eko Moektito
            [
                'title' => 'Yowis Ben',
                'release_year' => 2018,
                'genre' => 'Comedy, Music, Romance',
                'poster' => 'Yowis_Ben.jpg',
                'synopsis' => 'Bayu membentuk band berbahasa Jawa bernama Yowis Ben bersama Doni, Nando, dan Yayan demi membuktikan kemampuan mereka.',
                'description' => 'Film komedi musikal arahan Fajar Nugros dan Bayu Eko Moektito.',
            ],
            [
                'title' => 'Yowis Ben 2',
                'release_year' => 2019,
                'genre' => 'Comedy, Music, Drama',
                'poster' => null,
                'synopsis' => 'Band Yowis Ben merantau ke Bandung untuk menembus industri musik profesional sambil menghadapi konflik percintaan dan keluarga.',
                'description' => 'Sekuel kedua film komedi musikal Yowis Ben.',
            ],
            [
                'title' => 'Yowis Ben Finale',
                'release_year' => 2021,
                'genre' => 'Comedy, Music, Drama',
                'poster' => null,
                'synopsis' => 'Penutup perjalanan band Yowis Ben saat para anggotanya menghadapi persimpangan masa depan dan karier.',
                'description' => 'Bagian penutup seri film Yowis Ben.',
            ],
            [
                'title' => 'Sekawan Limo',
                'release_year' => 2024,
                'genre' => 'Comedy, Horror',
                'poster' => null,
                'synopsis' => 'Kisah horor komedi lima pendaki gunung yang melanggar pantangan lokal di Gunung Madyopuro.',
                'description' => 'Film horor komedi arahan Bayu Eko Moektito.',
            ],

            // Brandon Salim
            [
                'title' => 'Winter in Tokyo',
                'release_year' => 2016,
                'genre' => 'Drama, Romance',
                'poster' => null,
                'synopsis' => 'Kisah cinta dan persahabatan berlatar musim dingin di Tokyo yang melibatkan Ishida Keiko, Nishimura Kazuto, dan Tomoyuki.',
                'description' => 'Film drama romansa adaptasi novel Ilana Tan.',
            ],
            [
                'title' => 'The Underdogs',
                'release_year' => 2017,
                'genre' => 'Comedy, Drama',
                'poster' => null,
                'synopsis' => 'Empat sahabat yang kerap diremehkan di sekolah bertekad membuktikan diri dengan membentuk kanal YouTube.',
                'description' => 'Film komedi remaja garapan Adink Liwutang.',
            ],

            // Iko Uwais
            [
                'title' => 'Merantau',
                'release_year' => 2009,
                'genre' => 'Action, Drama',
                'poster' => null,
                'synopsis' => 'Pemuda Minangkabau bernama Yuda pergi merantau ke Jakarta dan harus melindungi Adik-beradik dari sindikat perdagangan manusia.',
                'description' => 'Film debut laga pencak silat Iko Uwais garapan Gareth Evans.',
            ],
            [
                'title' => 'The Raid',
                'release_year' => 2011,
                'genre' => 'Action, Crime, Thriller',
                'poster' => null,
                'synopsis' => 'Rama dan pasukan khusus polisi terjebak di dalam gedung apartemen kumuh yang dikuasai gembong kejahatan Tama Riyadi.',
                'description' => 'Film laga ikonik Indonesia arahan Gareth Evans.',
            ],
            [
                'title' => 'Headshot',
                'release_year' => 2016,
                'genre' => 'Action, Thriller',
                'poster' => null,
                'synopsis' => 'Pria yang mengalami amnesia setelah siuman dari koma harus menghadapi masa lalunya yang kelam dari kelompok kriminal berbahaya.',
                'description' => 'Film aksi thriller Indonesia arahan Timo Tjahjanto dan Kimo Stamboel.',
            ],
            [
                'title' => 'The Night Comes for Us',
                'release_year' => 2018,
                'genre' => 'Action, Crime, Thriller',
                'poster' => null,
                'synopsis' => 'Seorang mantan algojo organisasi kriminal triad berbalik melindungi seorang gadis kecil dari kejaran kawan lamanya, termasuk Arian.',
                'description' => 'Film laga aksi arahan Timo Tjahjanto.',
            ],

            // Joshua Suherman
            [
                'title' => 'Joshua Oh Joshua',
                'release_year' => 2000,
                'genre' => 'Drama, Family, Music',
                'poster' => null,
                'synopsis' => 'Jojo adalah anak jalanan ceria yang hidup bersama ibu angkatnya tanpa mengetahui asal-usul keluarga kandungnya.',
                'description' => 'Film drama keluarga musikal populer yang dibintangi Joshua Suherman.',
            ],
            [
                'title' => 'Tendangan dari Langit',
                'release_year' => 2011,
                'genre' => 'Drama, Sport',
                'poster' => null,
                'synopsis' => 'Wahyu bermimpi menjadi pemain sepak bola profesional bersama sahabatnya Purnomo di lereng Gunung Bromo.',
                'description' => 'Film drama olahraga arahan Hanung Bramantyo.',
            ],
            [
                'title' => 'Ganjil Genap',
                'release_year' => 2023,
                'genre' => 'Comedy, Romance',
                'poster' => null,
                'synopsis' => 'Gala yang baru putus setelah delapan tahun berpacaran dibantu sahabat-sahabatnya termasuk Nandi untuk menata ulang hidupnya.',
                'description' => 'Film komedi romantis adaptasi novel Almira Bastari.',
            ],

            // Reza Rahadian
            [
                'title' => 'Habibie & Ainun',
                'release_year' => 2012,
                'genre' => 'Biography, Drama, Romance',
                'poster' => null,
                'synopsis' => 'Kisah nyata perjalanan hidup, pengabdian, dan cinta sejati antara Presiden ke-3 RI B. J. Habibie dan Hasri Ainun Besari.',
                'description' => 'Film biografi romansa legendaris Indonesia.',
            ],
            [
                'title' => 'My Stupid Boss',
                'release_year' => 2016,
                'genre' => 'Comedy',
                'poster' => null,
                'synopsis' => 'Diana harus berhadapan setiap hari dengan tingkah absurd atasannya yang eksentrik dan keras kepala, Bossman, di Kuala Lumpur.',
                'description' => 'Film komedi box office peraih Piala Citra untuk Reza Rahadian.',
            ],
            [
                'title' => 'Layangan Putus the Movie',
                'release_year' => 2023,
                'genre' => 'Drama, Romance',
                'poster' => null,
                'synopsis' => 'Kelanjutan konflik rumah tangga dan hubungan Aris dengan Kinan serta Lidya setelah perceraian mereka.',
                'description' => 'Adaptasi layar lebar dari serial drama populer Indonesia.',
            ],

            // Yudha Keling
            [
                'title' => 'Koala Kumal',
                'release_year' => 2016,
                'genre' => 'Comedy, Romance',
                'poster' => null,
                'synopsis' => 'Dika mengalami patah hati yang membuatnya kehilangan kemampuan menulis buku hingga bertemu teman-teman dan Trisna.',
                'description' => 'Film komedi romantis karya Raditya Dika.',
            ],
            [
                'title' => 'Cek Toko Sebelah',
                'release_year' => 2016,
                'genre' => 'Comedy, Drama, Family',
                'poster' => null,
                'synopsis' => 'Erwin harus memilih antara karier cemerlang atau meneruskan toko kelontong keluarga milik ayahnya di tengah dinamika karyawan dan saudara.',
                'description' => 'Film drama komedi keluarga garapan Ernest Prakasa.',
            ],
            [
                'title' => 'After Met You',
                'release_year' => 2019,
                'genre' => 'Comedy, Drama, Romance',
                'poster' => null,
                'synopsis' => 'Ari menerima taruhan dari teman-temannya untuk menaklukkan hati siswi paling pintar dan dingin di sekolah.',
                'description' => 'Film drama komedi remaja garapan Patrick Effendy.',
            ],
        ];

        foreach ($movies as $movieData) {
            $existingMovie = Movie::where('title', $movieData['title'])
                ->where('release_year', $movieData['release_year'])
                ->first();

            if ($existingMovie) {
                $updates = [];
                foreach (['genre', 'poster', 'synopsis', 'description'] as $field) {
                    if (($existingMovie->{$field} === null || $existingMovie->{$field} === '') && $movieData[$field] !== null) {
                        $updates[$field] = $movieData[$field];
                    }
                }
                if (!empty($updates)) {
                    $existingMovie->update($updates);
                }
            } else {
                Movie::create($movieData);
            }
        }
    }
}
